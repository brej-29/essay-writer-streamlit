"""Claim-level verification of a drafted essay against the evidence ledger.

Layers (cheapest and most certain first):
1. Ledger check (deterministic): a citation id not in the ledger is a fabricated citation. 100% recall.
2. Numeric check (deterministic): every number in a cited sentence must appear in a cited source.
3. Lexical support (deterministic): content-word overlap with the best cited passage.
4. LLM judge (model-agnostic, ideally a *different* model than the writer): NLI-style label per claim.
5. Uncited-claim detector: factual-looking sentences with no citation are flagged.
6. Source health: retracted sources and year mismatches.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional

from verity import prompts
from verity.llm import LLM
from verity.research.sources import Ledger
from verity.textutil import cited_ids, numbers_in, overlap_score, split_sentences, strip_citations

FACT_CUES = re.compile(
    r"\b(studies|research|researchers|surveys?|data|evidence|reports?|experiments?|trials?|scientists|experts)\s+"
    r"(show|shows|showed|shown|found|find|finds|suggest|suggests|suggested|indicate|indicates|reveal|reveals|demonstrate|"
    r"demonstrates|confirm|confirms|estimate|estimates)\b|\baccording to\b|\ba (recent |large |new )?(study|survey|report|"
    r"meta-analysis|review|trial)\b|\b(per ?cent|million|billion|trillion|majority of|minority of|doubled|tripled|halved)\b"
    r"|\b(the )?(leading|main|primary|biggest|largest|single most important) (cause|driver|source|factor|predictor)s? of\b"
    r"|\b(double|doubles|triple|triples|halve|halves) (the )?(risk|rate|odds|chance|likelihood|number|amount)\b"
    r"|\b(is|are|was|were) (proven|scientifically proven|clinically proven)\b|\b(causes?|caused|prevents?|cures?) (cancer|disease|death|"
    r"obesity|depression|autism|dementia|diabetes)\b|\b(most|all|every|no) (experts|scientists|doctors|researchers|studies)\b", re.I)
YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")

STATUS_META = {
    "supported": {"label": "Supported", "color": "#34d399", "weight": 1.0},
    "partial": {"label": "Partly supported", "color": "#fbbf24", "weight": 0.5},
    "unsupported": {"label": "Unsupported", "color": "#f87171", "weight": 0.0},
    "contradicted": {"label": "Contradicted", "color": "#ef4444", "weight": 0.0},
    "fabricated_citation": {"label": "Fabricated citation", "color": "#dc2626", "weight": 0.0},
    "needs_citation": {"label": "Needs a source", "color": "#fb923c", "weight": 0.0},
    "opinion": {"label": "Analysis / opinion", "color": "#94a3b8", "weight": None},
}


@dataclass
class ClaimCheck:
    cid: str
    sentence: str
    section: str
    cited: List[str]
    status: str = "opinion"
    pid: Optional[str] = None
    evidence: str = ""
    rationale: str = ""
    lexical: float = 0.0
    numbers_missing: List[str] = field(default_factory=list)
    method: str = "rule"
    flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationReport:
    claims: List[ClaimCheck]
    score: float
    grade: str
    counts: Dict[str, int]
    source_flags: List[Dict[str, Any]]
    judge: str

    def to_dict(self) -> Dict[str, Any]:
        return {"claims": [c.to_dict() for c in self.claims], "score": self.score, "grade": self.grade,
                "counts": self.counts, "source_flags": self.source_flags, "judge": self.judge}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "VerificationReport":
        return VerificationReport(claims=[ClaimCheck(**c) for c in d.get("claims", [])], score=d.get("score", 0),
                                  grade=d.get("grade", "?"), counts=d.get("counts", {}),
                                  source_flags=d.get("source_flags", []), judge=d.get("judge", ""))

    def flagged(self) -> List[ClaimCheck]:
        return [c for c in self.claims if c.status in ("partial", "unsupported", "contradicted", "fabricated_citation", "needs_citation")]


def looks_factual(sentence: str) -> bool:
    s = strip_citations(sentence)
    if s.endswith("?") or len(s.split()) < 5:
        return False
    return bool(numbers_in(s) or FACT_CUES.search(s) or YEAR_RE.search(s))


def iter_sentences(markdown: str):
    """Yield (section_heading, sentence) for prose sentences, skipping headings and blank lines."""
    section = "Introduction"
    for block in re.split(r"\n\s*\n", markdown or ""):
        block = block.strip()
        if not block:
            continue
        for line in block.split("\n"):
            m = re.match(r"^\s*#{1,6}\s+(.*)$", line)
            if m:
                section = m.group(1).strip()
        body = "\n".join(l for l in block.split("\n") if not re.match(r"^\s*#{1,6}\s+", l))
        body = re.sub(r"^\s*[-*+]\s+|^\s*\d+\.\s+", "", body, flags=re.M)
        for s in split_sentences(body):
            if len(strip_citations(s).split()) >= 3:
                yield section, s


def _numbers_missing(sentence: str, texts: List[str]) -> List[str]:
    hay = " ".join(texts).replace(",", "")
    missing = []
    for n in numbers_in(sentence):
        core = n.rstrip("%")
        if YEAR_RE.fullmatch(core):
            continue  # years are checked separately
        if not re.search(rf"(?<![\d.]){re.escape(core)}(?![\d])", hay):
            missing.append(n)
    return missing


_POLARITY = [
    (r"higher|greater|more|above|larger|increase[sd]?|increasing|rose|rise[sn]?|gain(?:ed|s)?|improve[sd]?|better|positive(?:ly)?",
     r"lower|less|fewer|below|smaller|decrease[sd]?|decreasing|reduce[sd]?|reducing|fell|fall(?:en|s)?|lost|lose[s]?|worsen(?:ed|s)?|worse|negative(?:ly)?"),
]
_NEG = re.compile(r"\b(not|no|never|none|neither|nor|without|cannot|n't)\b", re.I)


def polarity_conflict(sentence: str, passage: str) -> Optional[str]:
    """Cheap deterministic check for claims that reuse a source's words but reverse its meaning."""
    s, p = strip_citations(sentence).lower(), (passage or "").lower()
    for a, b in _POLARITY:
        sa, sb = set(re.findall(rf"\b({a})\b", s)), set(re.findall(rf"\b({b})\b", s))
        pa, pb = set(re.findall(rf"\b({a})\b", p)), set(re.findall(rf"\b({b})\b", p))
        if sa and not sb and pb and not pa:
            return f"Says '{sorted(sa)[0]}' where the source says '{sorted(pb)[0]}'."
        if sb and not sa and pa and not pb:
            return f"Says '{sorted(sb)[0]}' where the source says '{sorted(pa)[0]}'."
    if len(_NEG.findall(s)) > len(_NEG.findall(p)):
        return "Adds a negation the source does not contain."
    nums = [n.rstrip("%") for n in numbers_in(s) if not YEAR_RE.fullmatch(n.rstrip("%"))]
    nums = list(dict.fromkeys(nums))
    if len(nums) >= 2:
        pos = []
        for n in nums[:2]:
            m = re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", p.replace(",", ""))
            pos.append(m.start() if m else None)
        if None not in pos and pos[0] > pos[1]:
            return f"Numbers {nums[0]} and {nums[1]} appear in the opposite order in the source (values swapped?)."
    return None


def best_aligned_sentence(sentence: str, passages: List[str]) -> str:
    """The single source sentence that best matches the claim. Polarity is compared against this, not against
    whole abstracts, which nearly always contain both 'increase' and 'decrease' somewhere."""
    cands = [x for p in passages for x in split_sentences(p or "") if len(x.split()) >= 4] or [p for p in passages if p]
    if not cands:
        return ""
    return max(cands, key=lambda x: overlap_score(sentence, x))


def _grade(score: float) -> str:
    return "A" if score >= 90 else "B" if score >= 80 else "C" if score >= 65 else "D" if score >= 50 else "F"


def score_claims(claims: List[ClaimCheck], source_flags: List[Dict[str, Any]]) -> tuple:
    counts: Dict[str, int] = {k: 0 for k in STATUS_META}
    for c in claims:
        counts[c.status] = counts.get(c.status, 0) + 1
    graded = [c for c in claims if STATUS_META.get(c.status, {}).get("weight") is not None]
    if not graded:  # nothing checkable: never award an A for an essay that makes no verifiable claims
        return 0.0, "N/A", counts
    base = sum(STATUS_META[c.status]["weight"] for c in graded) / len(graded)
    penalty = 0.12 * counts.get("fabricated_citation", 0) + 0.08 * counts.get("contradicted", 0)
    penalty += 0.08 * sum(1 for f in source_flags if f.get("type") == "retracted")
    score = round(max(0.0, min(1.0, base - penalty)) * 100, 1)
    return score, _grade(score), counts


def verify_essay(markdown: str, ledger: Ledger, judge: Optional[LLM], evidence_rule: str = "standard",
                 emit: Optional[Callable[..., None]] = None, batch_size: int = 6,
                 only_sentences: Optional[set] = None, prior: Optional[Dict[str, ClaimCheck]] = None) -> VerificationReport:
    emit = emit or (lambda *a, **k: None)
    claims: List[ClaimCheck] = []
    to_judge: List[ClaimCheck] = []
    source_flags: List[Dict[str, Any]] = []
    for i, (section, sent) in enumerate(iter_sentences(markdown)):
        ids = cited_ids(sent)
        c = ClaimCheck(cid=f"c{i + 1}", sentence=sent, section=section, cited=ids)
        if prior is not None and only_sentences is not None and sent not in only_sentences and sent in prior:
            old = prior[sent]
            c.status, c.pid, c.evidence, c.rationale, c.lexical = old.status, old.pid, old.evidence, old.rationale, old.lexical
            c.numbers_missing, c.method, c.flags = old.numbers_missing, old.method, old.flags
            claims.append(c)
            continue
        if ids:
            missing = [x for x in ids if ledger.get(x) is None]
            if missing:
                c.status, c.method = "fabricated_citation", "ledger"
                c.rationale = f"Cites {', '.join(missing)}, which is not in the verified source list."
                claims.append(c)
                continue
            passages = [(p.pid, p.text) for sid in ids for p in ledger.get(sid).passages] or \
                       [(sid, ledger.get(sid).text or ledger.get(sid).title) for sid in ids]
            best = max(passages, key=lambda pt: overlap_score(sent, pt[1]))
            c.pid, c.evidence = best[0], best[1]
            c.lexical = round(overlap_score(sent, best[1]), 3)
            c.numbers_missing = _numbers_missing(sent, [t for _, t in passages] +
                                                 [ledger.get(s).text for s in ids])
            for sid in ids:
                src = ledger.get(sid)
                if src.is_retracted:
                    c.flags.append(f"{sid} is retracted")
                for y in YEAR_RE.findall(strip_citations(sent)):
                    if src.year and re.search(rf"\b{y}\b.{{0,25}}\b(study|report|paper|survey|review|analysis)\b",
                                              sent, re.I) and int(y) != src.year:
                        c.flags.append(f"Sentence dates the work {y}, source {sid} is {src.year}")
            to_judge.append(c)
        else:
            if looks_factual(sent) and evidence_rule in ("strict", "standard"):
                c.status, c.method = "needs_citation", "rule"
                c.rationale = "States a fact or figure without a source."
            else:
                c.status = "opinion"
        claims.append(c)

    # LLM judge in batches, lexical fallback
    for b in range(0, len(to_judge), batch_size):
        batch = to_judge[b:b + batch_size]
        results: Dict[str, Dict[str, Any]] = {}
        if judge is not None:
            block = []
            for c in batch:
                psg = []
                for sid in c.cited:
                    src = ledger.get(sid)
                    ranked = sorted(src.passages, key=lambda p: -overlap_score(c.sentence, p.text))[:2]
                    psg += [f"({p.pid}) {p.text[:900]}" for p in ranked] or [f"({sid}) {src.text[:900]}"]
                block.append(f"- id: {c.cid}\n  claim: {strip_citations(c.sentence)}\n  passages:\n    " + "\n    ".join(psg))
            try:
                data = judge.complete_json("You are a meticulous fact-checker.",
                                           prompts.VERIFY_CLAIMS.format(claims="\n".join(block)),
                                           purpose="verify:claims", default={"results": []},
                                           ctx={"claims": [c.to_dict() for c in batch]})
                for r in (data or {}).get("results", []) if isinstance(data, dict) else []:
                    results[str(r.get("id"))] = r
            except Exception as e:  # noqa: BLE001
                emit("warn", message=f"Judge model failed, using lexical verification: {str(e)[:120]}")
        for c in batch:
            r = results.get(c.cid)
            label = str((r or {}).get("label", "")).lower().strip()
            if label in ("supported", "partial", "unsupported", "contradicted"):
                c.status, c.method = label, "llm+rules"
                c.rationale = str(r.get("rationale", ""))[:400]
                if r.get("pid"):
                    pid = str(r["pid"])
                    for sid in c.cited:
                        for p in ledger.get(sid).passages:
                            if p.pid == pid:
                                c.pid, c.evidence = pid, p.text
            else:
                c.method = "lexical"
                c.status = "supported" if c.lexical >= 0.6 else "partial" if c.lexical >= 0.35 else "unsupported"
                c.rationale = f"Lexical overlap with best passage: {c.lexical:.0%}."
            conflict = polarity_conflict(c.sentence, best_aligned_sentence(
                c.sentence, [p.text for sid in c.cited for p in ledger.get(sid).passages] or [c.evidence]))
            if conflict and c.status in ("supported", "partial"):
                c.status = "contradicted" if c.method == "lexical" else "partial"
                c.rationale = (c.rationale + " " + conflict).strip()
                c.flags.append("polarity")
            if c.numbers_missing and c.status in ("supported", "partial"):
                c.status = "unsupported"  # a figure the source does not contain is not 'partly' right
                c.rationale = (c.rationale + f" Number(s) {', '.join(c.numbers_missing)} not found in the cited source.").strip()
            if c.flags and c.status == "supported":
                c.status = "partial"
        emit("verify_progress", done=min(b + batch_size, len(to_judge)), total=len(to_judge))

    used = {sid for c in claims for sid in c.cited if ledger.get(sid)}
    for sid in sorted(used, key=lambda s: int(s[1:])):
        src = ledger.get(sid)
        if src.is_retracted:
            source_flags.append({"sid": sid, "type": "retracted", "message": f"{sid} '{src.title[:80]}' is retracted."})
        if not src.registry_verified and src.kind not in ("upload", "web", "encyclopedia"):
            source_flags.append({"sid": sid, "type": "unverified", "message": f"{sid} metadata not confirmed in a registry."})

    score, grade, counts = score_claims(claims, source_flags)
    return VerificationReport(claims=claims, score=score, grade=grade, counts=counts, source_flags=source_flags,
                              judge=judge.cfg.label() if judge else "lexical only")
