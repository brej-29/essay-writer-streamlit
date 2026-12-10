"""Tamper-evident provenance log + authorship analysis.

Every meaningful event (AI draft, AI repair, human edit, coach feedback) is appended to a SHA-256 hash chain.
Changing any earlier event breaks every later hash, so an exported log can be checked by anyone with
`verify_chain`. Authorship is measured by word-level diffing of the final text against every AI-produced
version, so you can show exactly which words you wrote.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field, asdict
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class ProvEvent:
    ts: float
    actor: str          # ai | human | system
    action: str
    detail: Dict[str, Any]
    content_hash: str
    prev_hash: str
    hash: str = ""

    def compute(self) -> str:
        payload = json.dumps({"ts": self.ts, "actor": self.actor, "action": self.action, "detail": self.detail,
                              "content_hash": self.content_hash, "prev_hash": self.prev_hash}, sort_keys=True)
        return sha(payload)


@dataclass
class ProvenanceLog:
    events: List[ProvEvent] = field(default_factory=list)
    ai_versions: List[str] = field(default_factory=list)

    def add(self, actor: str, action: str, content: str = "", **detail: Any) -> ProvEvent:
        prev = self.events[-1].hash if self.events else "GENESIS"
        ev = ProvEvent(ts=round(time.time(), 3), actor=actor, action=action, detail=detail,
                       content_hash=sha(content or ""), prev_hash=prev)
        ev.hash = ev.compute()
        self.events.append(ev)
        if actor == "ai" and content:
            self.ai_versions.append(content)
        return ev

    def to_dict(self) -> Dict[str, Any]:
        return {"events": [asdict(e) for e in self.events], "ai_versions": self.ai_versions}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ProvenanceLog":
        return ProvenanceLog(events=[ProvEvent(**e) for e in d.get("events", [])], ai_versions=d.get("ai_versions", []))


def verify_chain(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    prev = "GENESIS"
    for i, e in enumerate(events):
        ev = ProvEvent(**e)
        if ev.prev_hash != prev or ev.compute() != ev.hash:
            return {"valid": False, "broken_at": i}
        prev = ev.hash
    return {"valid": True, "events": len(events), "head": prev}


def authorship(final_text: str, ai_versions: List[str]) -> Dict[str, Any]:
    """Word-level attribution: which words in the final text also appear, in sequence, in any AI version."""
    words: List[str] = []
    para: List[int] = []  # paragraph index of each word, so the UI can keep headings and paragraphs
    for pi, block in enumerate(p for p in re.split(r"\n\s*\n", final_text or "") if p.strip()):
        for w in block.split():
            words.append(w)
            para.append(pi)
    if not words:
        return {"total_words": 0, "ai_words": 0, "human_words": 0, "human_pct": 0.0, "spans": []}
    ai_mask = [False] * len(words)
    for v in ai_versions:
        sm = SequenceMatcher(None, words, v.split(), autojunk=False)
        for blk in sm.get_matching_blocks():
            if blk.size >= 3:  # 3+ word runs count as AI-originated
                for k in range(blk.a, blk.a + blk.size):
                    ai_mask[k] = True
    spans, cur, start = [], None, 0
    keys = list(zip(ai_mask, para)) + [(None, -1)]
    for i, k in enumerate(keys):
        if k != cur:
            if cur is not None:
                spans.append({"who": "ai" if cur[0] else "human", "text": " ".join(words[start:i]), "para": cur[1]})
            cur, start = k, i
    ai_words = sum(ai_mask)
    return {"total_words": len(words), "ai_words": ai_words, "human_words": len(words) - ai_words,
            "human_pct": round(100 * (len(words) - ai_words) / len(words), 1), "spans": spans}


def report_markdown(log: ProvenanceLog, final_text: str, title: str = "") -> str:
    a = authorship(final_text, log.ai_versions)
    chain = verify_chain([asdict(e) for e in log.events])
    lines = [f"# Provenance report{(': ' + title) if title else ''}", "",
             f"- Words in final text: **{a['total_words']}**",
             f"- Written or rewritten by a human: **{a['human_words']}** ({a['human_pct']}%)",
             f"- Originating from AI output: **{a['ai_words']}**",
             f"- Hash chain: **{'valid' if chain['valid'] else 'BROKEN'}** ({len(log.events)} events, head `{chain.get('head', '')[:16]}`)",
             f"- Final text SHA-256: `{sha(final_text)}`", "", "## Timeline", ""]
    for e in log.events:
        t = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e.ts))
        det = ", ".join(f"{k}={v}" for k, v in e.detail.items() if not isinstance(v, (dict, list)))
        lines.append(f"- `{t}` **{e.actor}** · {e.action}{(' · ' + det) if det else ''} · `{e.hash[:12]}`")
    return "\n".join(lines) + "\n"
