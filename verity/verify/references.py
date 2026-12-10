"""Check any reference list (e.g. from ChatGPT, a student paper, a manuscript) against Crossref and OpenAlex.

Statuses:
  verified      – a registry record matches title, year and first author
  doi_mismatch  – the DOI resolves, but to a different work (a classic LLM hallucination pattern)
  mismatch      – a close record exists but details (year/author/title) differ
  not_found     – no plausible record anywhere: likely fabricated
  retracted     – the work exists but has been retracted
  error         – the registries could not be reached
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

import httpx

from verity.research import backends as B
from verity.research.sources import Source
from verity.textutil import title_similarity

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+[^\s\"<>.,;)\]])", re.I)
YEAR_IN_REF = re.compile(r"\((\d{4})[a-z]?\)|\b(19\d{2}|20\d{2})\b")

STATUS_INFO = {
    "verified": ("Verified", "#34d399", "Matches a registry record."),
    "doi_mismatch": ("DOI points elsewhere", "#ef4444", "The DOI exists but belongs to a different work."),
    "mismatch": ("Details differ", "#fbbf24", "A similar work exists, but year, authors or title differ."),
    "not_found": ("Not found", "#dc2626", "No matching record in Crossref or OpenAlex: likely fabricated."),
    "retracted": ("Retracted", "#b91c1c", "The work exists but was retracted."),
    "error": ("Could not check", "#94a3b8", "Registries unreachable."),
}


@dataclass
class ParsedRef:
    raw: str
    title: str = ""
    authors: List[str] = field(default_factory=list)
    year: Optional[int] = None
    doi: Optional[str] = None


@dataclass
class RefCheck:
    ref: ParsedRef
    status: str
    confidence: float
    match: Optional[Dict[str, Any]] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["label"], d["color"], d["explain"] = STATUS_INFO[self.status]
        return d


# ------------------------------------------------------------------------------ parsing

def split_references(text: str) -> List[str]:
    """Find the reference list and split it into entries."""
    t = text.replace("\r", "")
    m = re.search(r"(?im)^\s*(references|bibliography|works cited|sources|reference list)\s*:?\s*$", t)
    if m:
        t = t[m.end():]
    lines = [l.strip() for l in t.split("\n")]
    entries: List[str] = []
    buf = ""
    for l in lines:
        if not l:
            if buf:
                entries.append(buf.strip()); buf = ""
            continue
        starts_new = bool(re.match(r"^(\[\d+\]|\d+[.)]|[-*•])\s+", l)) or \
            bool(re.match(r"^[A-Z][A-Za-z'’\-]+,\s+([A-Z]\.|[A-Z][a-z]+)", l))
        if starts_new and buf:
            entries.append(buf.strip()); buf = ""
        buf += " " + l
    if buf.strip():
        entries.append(buf.strip())
    entries = [re.sub(r"^(\[\d+\]|\d+[.)]|[-*•])\s+", "", e).strip() for e in entries]
    return [e for e in entries if len(e) > 25 and (YEAR_IN_REF.search(e) or DOI_RE.search(e))]


def parse_reference(raw: str) -> ParsedRef:
    ref = ParsedRef(raw=raw)
    dm = DOI_RE.search(raw)
    if dm:
        ref.doi = dm.group(1).rstrip(".").lower()
    ym = YEAR_IN_REF.search(raw)
    if ym:
        ref.year = int(ym.group(1) or ym.group(2))
    # Title: quoted title (MLA/Chicago/IEEE) or text after "(Year)." (APA/Harvard)
    q = re.search(r"[\"“]([^\"”]{10,300})[\"”]", raw)
    if q:
        ref.title = q.group(1).strip(" .,")
    else:
        a = re.search(r"\(\d{4}[a-z]?\)\.?\s*(.+?)(?:\.\s+[A-Z(\d\"“]|\?\s|$)", raw)
        if a:
            ref.title = a.group(1).strip(" .")
        else:
            parts = [p.strip() for p in re.split(r"\.\s+", raw) if len(p.strip()) > 15]
            ref.title = parts[1] if len(parts) > 1 else (parts[0] if parts else raw[:150])
    head = raw.split("(")[0] if "(" in raw else raw.split(".")[0]
    ref.authors = [s.strip() for s in re.findall(r"([A-Z][A-Za-z'’\-]+)(?=,\s*[A-Z]\.|\s+[A-Z]\.|,\s*[A-Z][a-z]+)", head)][:6]
    return ref


# ------------------------------------------------------------------------------ checking

def _match_score(ref: ParsedRef, src: Source) -> Dict[str, Any]:
    ts = title_similarity(ref.title, src.title) if ref.title else 0.0
    year_ok = None if not (ref.year and src.year) else abs(ref.year - src.year) <= 1
    surnames = [a.split()[-1].lower() for a in src.authors if a.split()]
    author_ok = None
    if ref.authors and surnames:
        author_ok = any(a.lower() in surnames for a in ref.authors[:3])
    score = ts
    if year_ok is False:
        score -= 0.15
    if author_ok is False:
        score -= 0.15
    if author_ok:
        score += 0.05
    # "verified" needs positive corroboration and no contradiction
    corroborated = (year_ok is not False and author_ok is not False and (year_ok or author_ok)) or \
        (year_ok is None and author_ok is None and ts >= 0.97)
    if not corroborated:
        score = min(score, 0.79)
    return {"title_sim": round(ts, 3), "year_ok": year_ok, "author_ok": author_ok, "score": round(score, 3)}


_PARATEXT = re.compile(r"^(figure|fig\.|table|supplementary|appendix|erratum|correction)\b", re.I)


def _src_summary(s: Source) -> Dict[str, Any]:
    return {"title": s.title, "authors": s.authors[:5], "year": s.year, "venue": s.venue, "doi": s.doi,
            "url": s.url or (f"https://doi.org/{s.doi}" if s.doi else None), "retracted": bool(s.is_retracted),
            "cited_by": s.cited_by, "origin": s.origin}


def check_reference(ref: ParsedRef) -> RefCheck:
    notes: List[str] = []
    try:
        if ref.doi:
            src = B.resolve_doi(ref.doi)
            if src is None:
                notes.append(f"DOI {ref.doi} does not resolve.")
            else:
                ms = _match_score(ref, src)
                if ms["title_sim"] >= 0.75 or not ref.title:
                    status = "retracted" if src.is_retracted else ("verified" if ms["score"] >= 0.8 else "mismatch")
                    if ms["year_ok"] is False:
                        notes.append(f"Year differs: cited {ref.year}, record {src.year}.")
                    if ms["author_ok"] is False:
                        notes.append("First author does not match the record.")
                    return RefCheck(ref, status, max(0.0, min(1.0, ms["score"])), _src_summary(src) | ms, notes)
                notes.append(f"DOI resolves to a different work: “{src.title[:90]}”.")
                doi_target = _src_summary(src)
        cands: List[Source] = []
        query = " ".join(filter(None, [ref.title, " ".join(ref.authors[:2]), str(ref.year or "")])) or ref.raw[:200]
        with ThreadPoolExecutor(max_workers=2) as ex:
            f1 = B.submit_ctx(ex, B.search_crossref, query, 5)
            f2 = B.submit_ctx(ex, B.search_openalex_titles, ref.title or ref.raw[:200], 5)
            for f in (f1, f2):
                try:
                    cands += f.result()
                except Exception as e:  # noqa: BLE001
                    notes.append(f"Lookup error: {str(e)[:80]}")
        if not cands and any(n.startswith("Lookup error") for n in notes):
            return RefCheck(ref, "error", 0.0, None, notes)
        best, best_ms = None, {"score": 0.0}
        cands = [c for c in cands if not _PARATEXT.match(c.title or "") and c.kind != "component"]
        for s in cands:
            ms = _match_score(ref, s)
            if ms["score"] > best_ms["score"]:
                best, best_ms = s, ms
        if ref.doi and any("different work" in n for n in notes):
            if best is not None and best_ms["score"] >= 0.8:
                notes.append(f"The cited work exists with DOI {best.doi}.")
                return RefCheck(ref, "doi_mismatch", 0.9, _src_summary(best) | best_ms, notes)
            return RefCheck(ref, "doi_mismatch", 0.85, doi_target, notes)
        if best is None or best_ms["title_sim"] < 0.6:
            return RefCheck(ref, "not_found", 0.8 if cands else 0.6,
                            (_src_summary(best) | best_ms) if best else None, notes)
        if best.is_retracted:
            return RefCheck(ref, "retracted", 0.9, _src_summary(best) | best_ms, notes)
        if best_ms["score"] >= 0.82:
            if ref.doi and best.doi and ref.doi != best.doi and "does not resolve" in " ".join(notes):
                notes.append(f"Correct DOI is {best.doi}.")
                return RefCheck(ref, "doi_mismatch", 0.8, _src_summary(best) | best_ms, notes)
            return RefCheck(ref, "verified", min(1.0, best_ms["score"]), _src_summary(best) | best_ms, notes)
        if best_ms["year_ok"] is False:
            notes.append(f"Year differs: cited {ref.year}, record {best.year}.")
        if best_ms["author_ok"] is False:
            notes.append("Authors differ from the closest record.")
        if best_ms["title_sim"] < 0.8:
            notes.append("Title only partially matches the closest record.")
        return RefCheck(ref, "mismatch", round(best_ms["score"], 2), _src_summary(best) | best_ms, notes)
    except httpx.HTTPError as e:
        return RefCheck(ref, "error", 0.0, None, notes + [str(e)[:120]])


def check_references(refs: List[ParsedRef], workers: int = 4, progress=None) -> List[RefCheck]:
    out: List[Optional[RefCheck]] = [None] * len(refs)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {B.submit_ctx(ex, check_reference, r): i for i, r in enumerate(refs)}
        done = 0
        for f, i in list(futs.items()):
            out[i] = f.result()
            done += 1
            if progress:
                progress(done, len(refs))
    return [o for o in out if o is not None]
