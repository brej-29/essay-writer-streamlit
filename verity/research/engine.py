"""Iterative research: plan → parallel search → rank → read → verified notes → gap analysis → repeat."""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Sequence

from verity import prompts
from verity.llm import LLM
from verity.research.backends import BACKENDS, submit_ctx
from verity.research.sources import Ledger, Source
from verity.styles import RESEARCH_DEPTHS
from verity.textutil import BM25, GENERIC, dedupe_keep_order, fuzzy_find, stems, tokens

Emit = Callable[..., None]
MAX_SOURCES = {"quick": 10, "deep": 18}


def core_topic(topic: str) -> str:
    """The subject itself: drop 'Argumentative essay:'-style prefixes and trailing instructions ('Take a position.')."""
    t = re.sub(r"^[^:]{2,40}:\s*", "", (topic or "").strip())
    first = re.split(r"(?<=[?.!])\s", t, maxsplit=1)[0]
    return first if len(tokens(first)) >= 2 else t


def topic_term_weights(core: str, queries: Sequence[str] = ()) -> Dict[str, float]:
    terms = dedupe_keep_order(stems(core))
    qs = [set(stems(q)) for q in queries if q]
    out: Dict[str, float] = {}
    for t in terms:
        w = 0.3 if t in GENERIC else 1.0
        if qs:
            w *= 0.6 + 0.8 * sum(t in q for q in qs) / len(qs)
        out[t] = w
    return out


def _fallback_queries(brief: Dict[str, Any], topic: str, n: int) -> List[str]:
    qs = [topic[:80]]
    qs += [q for q in brief.get("key_questions", [])]
    return dedupe_keep_order(qs)[:n]


class ResearchEngine:
    def __init__(self, llm: LLM, backends: List[str], depth: str, emit: Emit,
                 search_fns: Optional[Dict[str, Callable[[str, int], List[Source]]]] = None):
        self.llm = llm
        self.backends = [b for b in backends if b in BACKENDS or (search_fns and b in search_fns)]
        self.depth = depth
        self.cfg = RESEARCH_DEPTHS.get(depth, RESEARCH_DEPTHS["quick"])
        self.emit = emit
        self.search_fns = search_fns or {k: v["fn"] for k, v in BACKENDS.items()}
        self.stats = {"queries": 0, "results": 0, "kept": 0, "retracted_excluded": 0, "errors": 0,
                      "notes_verified": 0, "notes_rejected": 0}

    # ------------------------------------------------------------------ searching
    def _search_all(self, queries: List[str]) -> List[Source]:
        jobs = [(q, b) for q in queries for b in self.backends]
        out: List[Source] = []
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(jobs)))) as ex:
            futs = {submit_ctx(ex, self.search_fns[b], q, self.cfg["per_query"]): (q, b) for q, b in jobs}
            for f in as_completed(futs):
                q, b = futs[f]
                try:
                    res = f.result()
                    out.extend(res)
                    self.emit("search", query=q, backend=BACKENDS.get(b, {}).get("label", b), n=len(res))
                except Exception as e:  # noqa: BLE001
                    self.stats["errors"] += 1
                    self.emit("warn", message=f"{BACKENDS.get(b, {}).get('label', b)} failed for '{q}': {str(e)[:120]}")
        self.stats["queries"] += len(queries)
        self.stats["results"] += len(out)
        return out

    def _rank(self, cands: List[Source], focus: str, core: str = "", queries: Sequence[str] = ()) -> List[Source]:
        """Score = BM25 against the research focus + weighted coverage of the core topic terms + credibility.
        Coverage stops 'Jewish Day School Education' outranking smartphone-ban papers for 'smartphones during the school day':
        generic words (school, day, students...) count little, terms the planner searched for repeatedly count more."""
        cands = [c for c in cands if c.title]
        if not cands:
            return []
        bm = BM25([f"{c.title} {c.title} {c.text[:1500]}" for c in cands])
        scores = bm.score(focus)
        mx = max(scores) or 1.0
        weights = topic_term_weights(core or focus, queries)
        total_w = sum(weights.values()) or 1.0
        anchors = [t for t in weights if t not in GENERIC]  # the specific terms: 'home', 'productivity', 'smartphone'
        for c, s in zip(cands, scores):
            doc = set(stems(f"{c.title} {c.text[:2500]}"))
            cov = sum(w for t, w in weights.items() if t in doc) / total_w
            c.coverage = round(cov, 3)
            c.anchor_cov = round(sum(t in doc for t in anchors) / len(anchors), 3) if anchors else 1.0
            text_bonus = 0.1 if len(c.text) > 200 else (-0.3 if len(c.text) < 60 else 0)
            c.relevance = round(0.45 * (s / mx) + 0.35 * cov + 0.2 * c.credibility() + text_bonus, 4)
        return sorted(cands, key=lambda c: -c.relevance)

    # ------------------------------------------------------------------ LLM screen
    def _screen(self, cands: List[Source], topic: str, questions: List[str], limit: int) -> List[Source]:
        """Optional semantic screen by the research model on top of the lexical ranking. If the model returns
        nothing usable (or the demo model is in use), the lexical ranking stands unchanged."""
        head = [c for c in cands if getattr(c, "coverage", 1.0) > 0][:limit]
        if len(head) < 3 or self.llm is None:
            return cands
        lines = [f"{i}: {c.title[:160]} — {(c.text or '')[:260].replace(chr(10), ' ')}" for i, c in enumerate(head)]
        try:
            data = self.llm.complete_json("You are a careful research librarian.",
                                          prompts.RELEVANCE_SCREEN.format(topic=topic, questions="; ".join(questions[:6]),
                                                                          candidates="\n".join(lines)),
                                          purpose="research:screen", default={}, ctx={"topic": topic})
        except Exception as e:  # noqa: BLE001
            self.emit("warn", message=f"Relevance screen skipped: {str(e)[:100]}")
            return cands
        keep = data.get("keep") if isinstance(data, dict) else None
        if not isinstance(keep, list):
            return cands
        keep_idx = {int(k) for k in keep if str(k).strip().lstrip("-").isdigit() and 0 <= int(k) < len(head)}
        if len(keep_idx) < min(2, len(head)):  # a screen that rejects (nearly) everything is more likely wrong than right
            return cands
        dropped = [head[i] for i in range(len(head)) if i not in keep_idx]
        for d in dropped:
            self.stats["screened_out"] = self.stats.get("screened_out", 0) + 1
        if dropped:
            self.emit("info", message=f"Relevance screen removed {len(dropped)} off-topic result(s), e.g. '{dropped[0].title[:80]}'.")
        dropped_ids = {id(d) for d in dropped}
        return [c for c in cands if id(c) not in dropped_ids]

    # ------------------------------------------------------------------ notes
    def _notes(self, ledger: Ledger, sids: List[str], questions: List[str]) -> List[Dict[str, Any]]:
        all_notes: List[Dict[str, Any]] = []
        for i in range(0, len(sids), 5):
            batch = sids[i:i + 5]
            data = self.llm.complete_json(
                "You are a careful research assistant.",
                prompts.EVIDENCE_NOTES.format(questions="; ".join(questions[:6]), evidence=ledger.evidence_block(batch)),
                purpose="research:notes", default={"notes": []},
                ctx={"ledger": ledger, "sids": batch})
            for n in (data or {}).get("notes", []) if isinstance(data, dict) else []:
                src = ledger.get(str(n.get("sid", "")))
                if not src or not n.get("quote"):
                    continue
                hay = " ".join(p.text for p in src.passages) or src.text
                _, _, ratio = fuzzy_find(str(n["quote"]), hay)
                if ratio >= 0.85:
                    n["verified_quote"] = True
                    src.notes.append(n)
                    all_notes.append(n)
                    self.stats["notes_verified"] += 1
                else:
                    self.stats["notes_rejected"] += 1
                    self.emit("warn", message=f"Dropped a note on {src.sid}: its quote is not in the source (possible hallucination).")
        return all_notes

    # ------------------------------------------------------------------ main loop
    def run(self, brief: Dict[str, Any], topic: str, ledger: Ledger) -> Dict[str, Any]:
        rounds = self.cfg["rounds"]
        if rounds == 0 or not self.backends:
            return {"sub_questions": brief.get("key_questions", []), "queries": [], "notes": [], "stats": self.stats}
        cap = MAX_SOURCES.get(self.depth, 10)
        plan = self.llm.complete_json(
            "You are a research librarian.",
            prompts.RESEARCH_PLAN.format(brief=json.dumps(brief)[:3000], n_sources=len(ledger), n_queries=self.cfg["queries"]),
            purpose="research:plan", default={}, ctx={"brief": brief, "topic": topic})
        sub_q = (plan or {}).get("sub_questions") or brief.get("key_questions", [])
        queries = dedupe_keep_order((plan or {}).get("queries") or [])[: self.cfg["queries"]] or \
            _fallback_queries(brief, topic, self.cfg["queries"])
        self.emit("research_plan", sub_questions=sub_q, queries=queries)
        focus = " ".join([topic, brief.get("thesis", "")] + list(sub_q))
        used: List[str] = []
        notes: List[Dict[str, Any]] = []
        for r in range(rounds):
            queries = [q for q in queries if q.lower() not in {u.lower() for u in used}]
            if not queries:
                break
            used += queries
            self.emit("research_round", round=r + 1, of=rounds, queries=queries)
            cands = self._rank(self._search_all(queries), focus, core_topic(topic), used)
            # coverage gate relative to the best candidate, so awkward topic wording can't starve the ledger
            gate = min(0.45, 0.6 * max((getattr(c, "coverage", 0.0) for c in cands), default=0.0))
            n_anchor = len([t for t in topic_term_weights(core_topic(topic)) if t not in GENERIC])
            need = 1.0 if n_anchor <= 2 else 0.67 if n_anchor == 3 else 0.5
            anchor_gate = min(need, max((getattr(c, "anchor_cov", 1.0) for c in cands), default=1.0))
            cands = self._screen(cands, topic, sub_q, limit=cap * 2)
            new_ids: List[str] = []
            # per-round budget, so gap-analysis rounds in deep research can still add sources
            round_cap = cap if rounds == 1 else -(-cap * (r + 1) // rounds)
            for c in cands:
                if len(ledger) >= round_cap:
                    break
                if len((c.text or "").strip()) < len(c.title or "") + 60:
                    # title-only records (no abstract or body) can't support a claim; don't let them pose as evidence
                    self.stats["no_text_skipped"] = self.stats.get("no_text_skipped", 0) + 1
                    continue
                if c.is_retracted:
                    self.stats["retracted_excluded"] += 1
                    self.emit("warn", message=f"Excluded retracted paper: {c.title[:90]}")
                    continue
                if c.relevance < 0.25 or getattr(c, "coverage", 1.0) < gate or getattr(c, "anchor_cov", 1.0) < anchor_gate:
                    self.stats["off_topic_skipped"] = self.stats.get("off_topic_skipped", 0) + 1
                    continue
                before = len(ledger)
                s = ledger.add(c)
                if len(ledger) > before:
                    new_ids.append(s.sid)
                    self.emit("source", source=s.to_dict())
            self.stats["kept"] = len(ledger)
            ledger.build_passages(focus)
            if new_ids:
                notes += self._notes(ledger, new_ids, sub_q)
            if r < rounds - 1:
                gap = self.llm.complete_json(
                    "You are a research supervisor.",
                    prompts.GAP_ANALYSIS.format(
                        questions="; ".join(sub_q),
                        notes="\n".join(f"- [{n['sid']}] {n.get('finding', '')}" for n in notes[-30:]) or "(none)",
                        n_queries=self.cfg["queries"]),
                    purpose="research:gaps", default={}, ctx={"brief": brief, "topic": topic, "round": r})
                queries = dedupe_keep_order((gap or {}).get("queries") or [])[: self.cfg["queries"]]
                self.emit("research_gaps", gaps=(gap or {}).get("gaps", []), queries=queries)
        return {"sub_questions": sub_q, "queries": used, "notes": notes, "stats": self.stats}
