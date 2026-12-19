"""The Verity writing pipeline.

brief → (deep) research → outline → streamed section drafting → verification →
targeted repair loop (only failing sentences are touched) → editorial critique →
optional polish that is *reverted if it lowers verified accuracy* → final render.

Runs in a worker thread and streams events through a queue, so any UI (Streamlit, CLI, tests)
can consume it as a generator.
"""
from __future__ import annotations

import contextvars
import json
import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field, asdict
from collections import Counter
from typing import Any, Callable, Dict, Iterator, List, Optional

from verity import prompts
from verity.citations import final_markdown
from verity.jsonutil import conform
from verity.llm import EmptyResponse, LLMError, ModelRouter
from verity.provenance import ProvenanceLog
from verity.research.backends import using_env
from verity.research.engine import ResearchEngine
from verity.research.sources import Ledger, Source
from verity.styles import EVIDENCE_RULES, mode as get_mode
from verity.textutil import BM25, cited_ids, dedupe_keep_order, split_sentences, strip_citations, word_count
from verity.verify.claims import ClaimCheck, VerificationReport, verify_essay

STAGES = ["brief", "research", "outline", "draft", "verify", "repair", "edit", "final"]
STAGE_LABELS = {"brief": "Brief", "research": "Research", "outline": "Outline", "draft": "Draft",
                "verify": "Verify", "repair": "Repair", "edit": "Edit", "final": "Final"}


class RunCancelled(Exception):
    """Raised inside the worker thread when the user stops a run."""


@dataclass
class WriteConfig:
    topic: str
    mode: str = "general"
    audience: str = "General readers"
    words: int = 1000
    citation_style: str = "APA"
    research_depth: str = "quick"
    backends: List[str] = field(default_factory=lambda: ["openalex", "crossref"])
    repair_rounds: int = 2
    polish: bool = True
    evidence_rule: Optional[str] = None
    voice_profile: Optional[Dict[str, Any]] = None
    voice_profile_name: Optional[str] = None
    extra_instructions: str = ""
    user_sources: List[Dict[str, Any]] = field(default_factory=list)

    def rule(self) -> str:
        return self.evidence_rule or get_mode(self.mode)["evidence_rule"]


def _n_sections(words: int) -> int:
    return 4 if words <= 700 else 5 if words <= 1200 else 6 if words <= 1900 else 7


def _split_sections(md: str) -> List[str]:
    """Split markdown into [preamble/title, section1, section2...] keeping headings."""
    parts: List[str] = []
    cur: List[str] = []
    for line in md.split("\n"):
        if line.startswith("## ") and cur:
            parts.append("\n".join(cur).strip())
            cur = []
        cur.append(line)
    if cur:
        parts.append("\n".join(cur).strip())
    return parts


BAD = ("fabricated_citation", "unsupported", "contradicted", "needs_citation")


def not_worse(new: VerificationReport, old: VerificationReport, slack: float = 0.0) -> bool:
    """An edit may stand only if the score holds AND it adds no failing claims. The score alone can rise while a
    claim breaks, because upgrading several 'partial' claims outweighs one new 'unsupported' one."""
    def bad(r: VerificationReport) -> int:
        return sum(r.counts.get(k, 0) for k in BAD)
    return new.score >= old.score - slack and bad(new) <= bad(old)


class Pipeline:
    def __init__(self, cfg: WriteConfig, router: ModelRouter,
                 search_fns: Optional[Dict[str, Callable]] = None, on_event: Optional[Callable[[Dict], None]] = None,
                 research_env: Optional[Dict[str, str]] = None):
        self.cfg = cfg
        self.research_env = dict(research_env or {})  # this session's research keys; never stored in results
        self.router = router
        self.search_fns = search_fns
        self.mode = get_mode(cfg.mode)
        self.ledger = Ledger()
        self.prov = ProvenanceLog()
        self.run_id = uuid.uuid4().hex[:12]
        self.timings: Dict[str, float] = {}
        self._q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self.on_event = on_event
        self.result: Dict[str, Any] = {}
        self.fixes: List[Dict[str, Any]] = []
        self._cancel = threading.Event()

    def cancel(self) -> None:
        """Ask the run to stop at its next checkpoint (any emitted event, i.e. between tokens, sources, claims)."""
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    # ------------------------------------------------------------------ events
    def emit(self, type_: str, **data: Any) -> None:
        if self._cancel.is_set() and type_ not in ("cancelled", "error", "done"):
            raise RunCancelled()
        ev = {"type": type_, "ts": time.time(), **data}
        self._q.put(ev)
        if self.on_event:
            self.on_event(ev)

    def _stage(self, name: str, status: str, **data: Any) -> None:
        if status == "start":
            self.timings[name] = time.time()
        elif name in self.timings and status in ("done", "skipped"):
            self.timings[name] = round(time.time() - self.timings[name], 2)
        self.emit("stage", stage=name, status=status, **data)

    # ------------------------------------------------------------------ public
    def stream(self) -> Iterator[Dict[str, Any]]:
        t = threading.Thread(target=contextvars.copy_context().run, args=(self._safe_run,), daemon=True)
        t.start()
        while True:
            ev = self._q.get()
            if ev is None:
                break
            yield ev
        t.join(timeout=1)

    def run_sync(self) -> Dict[str, Any]:
        for _ in self.stream():
            pass
        return self.result

    def _safe_run(self) -> None:
        try:
            with using_env(self.research_env):
                self.result = self._run()
            self.emit("done", result=self.result)
        except RunCancelled:
            self.emit("cancelled", message="Run cancelled.")
        except LLMError as e:
            self.emit("error", message=str(e))
        except Exception as e:  # noqa: BLE001
            self.emit("error", message=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
        finally:
            self._q.put(None)

    # ------------------------------------------------------------------ helpers
    def _voice_block(self) -> str:
        vp = self.cfg.voice_profile
        if not vp:
            return ""
        do = "; ".join(vp.get("do", [])[:6])
        dont = "; ".join(vp.get("dont", [])[:6])
        return (f"WRITE IN THIS PERSON'S VOICE: {vp.get('voice_summary', '')} Rhythm: {vp.get('rhythm', '')}. "
                f"Signature moves: {'; '.join(vp.get('signature_moves', [])[:5])}. Do: {do}. Avoid: {dont}.")

    def _ledger_ctx(self) -> Dict[str, Any]:
        return {"ledger": self.ledger, "mode": self.cfg.mode, "topic": self.cfg.topic}

    # ------------------------------------------------------------------ the run
    def _run(self) -> Dict[str, Any]:
        cfg, m = self.cfg, self.mode
        writer, verifier, researcher = self.router.get("writer"), self.router.get("verifier"), self.router.get("research")
        self.prov.add("human", "brief", cfg.topic, mode=cfg.mode, words=cfg.words, depth=cfg.research_depth)
        self.emit("models", models=self.router.describe())

        # 1. brief ---------------------------------------------------------------
        self._stage("brief", "start")
        brief = writer.complete_json(
            "You are a senior editor.",
            prompts.BRIEF.format(mode_label=m["label"], voice=m["voice"], audience=cfg.audience, words=cfg.words)
            + f"\n\nTopic / assignment:\n{cfg.topic}\n{('Extra instructions: ' + cfg.extra_instructions) if cfg.extra_instructions else ''}",
            purpose="brief", shape={"title": str, "thesis": str, "key_questions": [str]}, ctx={"topic": cfg.topic, "mode": cfg.mode})
        brief.setdefault("title", cfg.topic[:80])
        brief.setdefault("thesis", cfg.topic)
        brief.setdefault("key_questions", [cfg.topic])
        self._stage("brief", "done", brief=brief)

        # 2. sources: user-provided first, then research ------------------------
        for d in cfg.user_sources:
            s = self.ledger.add(Source.from_dict(d) if "title" in d else Source(**d))
            self.emit("source", source=s.to_dict())
        self._stage("research", "start", depth=cfg.research_depth)
        research: Dict[str, Any] = {"sub_questions": brief.get("key_questions", []), "queries": [], "notes": [], "stats": {}}
        if cfg.research_depth != "off":
            eng = ResearchEngine(researcher, cfg.backends, cfg.research_depth, self.emit, self.search_fns)
            research = eng.run(brief, cfg.topic, self.ledger)
        focus = " ".join([cfg.topic, brief.get("thesis", "")] + list(research.get("sub_questions", [])))
        self.ledger.build_passages(focus)
        self.prov.add("system", "sources", json.dumps(self.ledger.ids()), n=len(self.ledger))
        self._stage("research", "done" if cfg.research_depth != "off" or cfg.user_sources else "skipped",
                    n_sources=len(self.ledger), stats=research.get("stats", {}))

        # 3. outline -------------------------------------------------------------
        self._stage("outline", "start")
        n_sec = _n_sections(cfg.words)
        source_list = "\n".join(f"[{s.sid}] {s.title} ({s.year or 'n.d.'}) — {(s.notes[0].get('finding') or s.notes[0]['quote'] if s.notes else s.text[:200])}"
                                for s in self.ledger) or "(no sources: write argument and analysis only, no citations)"
        outline = writer.complete_json(
            "You are a structural editor.",
            prompts.OUTLINE.format(mode_label=m["label"], voice=m["voice"], structure=m["structure"],
                                   brief=json.dumps(brief)[:3000], words=cfg.words, n_sections=n_sec,
                                   source_list=source_list),
            purpose="outline", shape={"title": str, "thesis": str, "sections": [dict]},
            ctx={**self._ledger_ctx(), "brief": brief, "n_sections": n_sec})
        sections = [conform(s, {"heading": str, "purpose": str}) for s in outline.get("sections", [])]
        sections = [s for s in sections if s.get("heading")]
        if not sections:
            sections = [{"heading": h, "purpose": "", "points": []} for h in ("Introduction", "Discussion", "Conclusion")]
        valid = set(self.ledger.ids())
        for s in sections:
            pts = s.get("points")
            s["points"] = [conform(p, {"text": str, "evidence": [str]}) if isinstance(p, dict) else str(p)
                           for p in (pts if isinstance(pts, list) else [])]
            for p in s["points"]:
                if isinstance(p, dict):
                    p["evidence"] = [e for e in p.get("evidence", []) if e in valid]
            s.setdefault("words", max(80, cfg.words // max(1, len(sections))))
        outline["sections"] = sections
        title = outline.get("title") or brief["title"]
        thesis = outline.get("thesis") or brief["thesis"]
        self._stage("outline", "done", outline=outline)

        # 4. draft (streamed, per section) ----------------------------------------
        self._stage("draft", "start")
        system = prompts.DRAFT_SYSTEM.format(mode_label=m["label"], voice=m["voice"], voice_profile=self._voice_block(),
                                             evidence_rule=EVIDENCE_RULES[cfg.rule()])
        if not len(self.ledger):
            system += "\nNo sources are available: do not use any [S#] citations; avoid specific statistics."
        texts: List[str] = [f"# {title}"]
        all_passages = [(p.pid, p.text, s.sid) for s in self.ledger for p in s.passages]
        bm = BM25([t for _, t, _ in all_passages]) if all_passages else None
        used: Counter = Counter()  # how often each source was already cited, so later sections reach for fresh evidence
        for i, sec in enumerate(sections):
            ids = sorted({e for p in sec.get("points", []) if isinstance(p, dict) for e in p.get("evidence", [])
                          if self.ledger.get(e)}, key=lambda x: int(x[1:]))
            if bm is not None:
                q = sec["heading"] + " " + sec.get("purpose", "") + " " + " ".join(
                    p.get("text", "") if isinstance(p, dict) else str(p) for p in sec.get("points", []))
                ranked = [all_passages[idx][2] for idx, sc in bm.top(q, 40) if sc > 0]
                extras = sorted(dedupe_keep_order([x for x in ranked if x not in ids]), key=lambda x: used[x])
                ids += extras[:4]
            ids = sorted(ids, key=lambda x: used[x])[:8]
            points = "\n".join(f"- {p.get('text', '')} {('(evidence: ' + ', '.join(p['evidence']) + ')') if p.get('evidence') else ''}"
                               if isinstance(p, dict) else f"- {p}" for p in sec.get("points", []))
            prev = ""
            if len(texts) > 1:
                prev = "End of the previous section (for continuity, do not repeat):\n" + " ".join(texts[-1].split()[-90:])
            pos = "This is the opening section." if i == 0 else "This is the final section." if i == len(sections) - 1 else ""
            user = prompts.DRAFT_SECTION.format(title=title, thesis=thesis, heading=sec["heading"], words=sec.get("words", 200),
                                                purpose=sec.get("purpose", ""), position_note=pos, points=points or "- (use judgement)",
                                                evidence=self.ledger.evidence_block(ids) or "(none)", previous=prev)
            self.emit("section_start", index=i, heading=sec["heading"], total=len(sections))
            buf = ""
            for tok in writer.stream(system, user, purpose="draft",
                                     ctx={**self._ledger_ctx(), "section": sec, "ids": ids, "index": i, "n": len(sections)}):
                buf += tok
                self.emit("token", index=i, text=tok)
            buf = buf.strip()
            if not buf.startswith("## "):
                buf = f"## {sec['heading']}\n\n{buf}"
            texts.append(buf)
            used.update(cited_ids(buf))
            self.emit("section_done", index=i, text=buf)
        draft = "\n\n".join(texts)
        drafts = [{"label": "First draft", "markdown": draft}]
        self.prov.add("ai", "draft", draft, model=writer.cfg.label(), words=word_count(draft))
        self._stage("draft", "done", words=word_count(draft))

        # 5. verify -----------------------------------------------------------------
        self._stage("verify", "start")
        report = verify_essay(draft, self.ledger, verifier, cfg.rule(), emit=self.emit)
        history = [{"stage": "First draft", "score": report.score, "grade": report.grade, "counts": report.counts}]
        self.prov.add("system", "verify", draft, score=report.score, judge=report.judge)
        self._stage("verify", "done", report=report.to_dict())

        # 6. targeted repair loop -------------------------------------------------
        self._stage("repair", "start")
        current = draft
        for rnd in range(cfg.repair_rounds):
            flagged = report.flagged()
            if not flagged:
                break
            n_fixes = len(self.fixes)
            repaired, changed = self._repair(current, flagged, writer)
            if not changed:
                break
            prior = {c.sentence: c for c in report.claims}
            rep = verify_essay(repaired, self.ledger, verifier, cfg.rule(), emit=self.emit,
                               only_sentences=changed, prior=prior)
            # deleting every checkable claim gives N/A (score 0): that is a valid outcome, not a regression
            if rep.grade != "N/A" and not not_worse(rep, report):
                del self.fixes[n_fixes:]
                self.emit("warn", message=f"Repair round {rnd + 1} weakened verified accuracy "
                                          f"(score {report.score} to {rep.score}); reverted.")
                break
            current, report = repaired, rep
            label = f"Repair {rnd + 1}"
            drafts.append({"label": label, "markdown": current})
            history.append({"stage": label, "score": report.score, "grade": report.grade, "counts": report.counts})
            self.prov.add("ai", "repair", current, round=rnd + 1, changed=len(changed), score=report.score)
            self.emit("repair_round", round=rnd + 1, changed=len(changed), score=report.score, grade=report.grade)
        self._stage("repair", "done", rounds=len(history) - 1, score=report.score)

        # 7. editorial critique + guarded polish ------------------------------------
        self._stage("edit", "start")
        critique = verifier.complete_json(
            "You are a demanding editor.",
            prompts.CRITIQUE.format(mode_label=m["label"], rubric=", ".join(m["rubric"]), voice=m["voice"],
                                    draft=strip_citations(current)[:14000]),
            purpose="critique", shape={"criteria": [dict], "strengths": [str], "top_fixes": [dict]},
            ctx={**self._ledger_ctx(), "draft": current, "rubric": m["rubric"]})
        polished_kept = None
        if cfg.polish and critique.get("top_fixes"):
            notes_by_sec: Dict[str, List[str]] = {}
            for f in critique.get("top_fixes", [])[:6]:
                notes_by_sec.setdefault(str(f.get("section", "global")).lower(), []).append(str(f.get("fix", "")))
            parts = _split_sections(current)
            new_parts = [parts[0]]
            for part in parts[1:]:
                heading = part.split("\n", 1)[0][3:].strip().lower()
                notes = notes_by_sec.get(heading, []) + notes_by_sec.get("global", [])
                if not notes:
                    new_parts.append(part)
                    continue
                try:
                    rev = writer.complete(system, prompts.POLISH.format(voice=m["voice"], notes="; ".join(notes), section=part),
                                          purpose="polish", ctx={**self._ledger_ctx(), "section_text": part}).strip()
                except EmptyResponse:  # polish is optional: keep the verified section
                    rev = ""
                ok = rev.startswith("## ") and set(cited_ids(rev)) <= set(self.ledger.ids()) and word_count(rev) > 0.6 * word_count(part)
                new_parts.append(rev if ok else part)
            polished = "\n\n".join(new_parts)
            if polished != current:
                rep2 = verify_essay(polished, self.ledger, verifier, cfg.rule(), emit=self.emit)
                if not_worse(rep2, report, slack=0.5):
                    current, report, polished_kept = polished, rep2, True
                    drafts.append({"label": "Edited", "markdown": current})
                    history.append({"stage": "Edited", "score": report.score, "grade": report.grade, "counts": report.counts})
                    self.prov.add("ai", "polish", current, score=report.score)
                else:
                    polished_kept = False
                    self.emit("warn", message=f"Editorial polish weakened verified accuracy (score {report.score} to {rep2.score}); reverted.")
        self._stage("edit", "done", critique=critique, polished=polished_kept)

        # 8. final ------------------------------------------------------------------
        self._stage("final", "start")
        rendered, order = final_markdown(current, self.ledger, cfg.citation_style)
        self.prov.add("system", "final", current, score=report.score, grade=report.grade)
        result = {
            "run_id": self.run_id, "created": time.time(), "config": asdict(cfg) | {"user_sources": [
                {"title": s.get("title")} for s in cfg.user_sources]},
            "title": title, "thesis": thesis, "brief": brief, "research": {k: v for k, v in research.items()},
            "sources": self.ledger.to_list(), "cited_order": order, "outline": outline, "drafts": drafts,
            "verification": report.to_dict(), "verification_history": history, "critique": critique,
            "fixes": self.fixes, "warnings": [], "final_markdown": current, "rendered_markdown": rendered, "words": word_count(current),
            "provenance": self.prov.to_dict(), "timings": self.timings, "models": self.router.describe(),
            "calls": [asdict(c) for c in self.router.all_calls()],
        }
        self._stage("final", "done")
        return result

    # ------------------------------------------------------------------ repair
    def _repair(self, text: str, flagged: List[ClaimCheck], writer) -> tuple:
        items, lookup = [], {}
        all_passages = [(p.pid, p.text, s.sid) for s in self.ledger for p in s.passages]
        bm = BM25([t for _, t, _ in all_passages]) if all_passages else None
        for c in flagged[:14]:
            ev_lines = []
            if c.cited and c.status != "fabricated_citation":
                for sid in c.cited:
                    src = self.ledger.get(sid)
                    if src:
                        ev_lines += [f"({p.pid}) {p.text[:700]}" for p in src.passages[:3]]
            elif bm is not None:
                for idx, sc in bm.top(strip_citations(c.sentence), 3):
                    if sc > 0:
                        pid, t, _ = all_passages[idx]
                        ev_lines.append(f"({pid}) {t[:700]}")
            items.append(f"- id: {c.cid}\n  sentence: {c.sentence}\n  problem: {c.status} — {c.rationale}\n  evidence:\n    "
                         + ("\n    ".join(ev_lines) if ev_lines else "(no relevant evidence)"))
            lookup[c.cid] = c
        data = writer.complete_json("You are a careful fact-correcting editor.",
                                    prompts.REPAIR.format(voice=self.mode["voice"], items="\n".join(items)),
                                    purpose="repair", shape={"fixes": [dict]},
                                    ctx={**self._ledger_ctx(), "flagged": [c.to_dict() for c in flagged[:14]]})
        changed: set = set()
        valid = set(self.ledger.ids())
        for fx in data.get("fixes", []):
            c = lookup.get(str(fx.get("id")))
            if not c or c.sentence not in text:
                continue
            action = str(fx.get("action", "")).lower()
            new = str(fx.get("text") or "").strip()
            if action == "delete" or not new:
                text = text.replace(c.sentence, "", 1)
            else:
                if not set(cited_ids(new)) <= valid:  # never let a repair introduce a fake citation
                    continue
                text = text.replace(c.sentence, new, 1)
                for s in split_sentences(new):
                    changed.add(s)
            fix = {"cid": c.cid, "status": c.status, "action": action, "before": c.sentence, "after": new, "why": c.rationale}
            self.fixes.append(fix)
            self.emit("repair_fix", **fix)
            changed.add(c.sentence)
        text = "\n".join(l.rstrip() for l in text.split("\n"))
        while "  " in text:
            text = text.replace("  ", " ")
        return text, changed
