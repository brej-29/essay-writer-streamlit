"""Source + evidence ledger: the only things an essay is allowed to cite."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, asdict
from datetime import date
import html
from typing import Any, Dict, List, Optional

from verity.textutil import BM25, chunk_text, normalize, title_similarity


_ROLE_WORDS = {"journalist", "editor", "editors", "staff", "anonymous", "unknown", "admin", "author", "authors",
               "contributor", "contributors", "reporter", "correspondent", "writer", "team", "et", "al", "al.", "n/a"}


def clean_authors(names: List[str]) -> List[str]:
    """Registries sometimes list roles ('journalist'), empty strings or duplicates as authors."""
    out: List[str] = []
    for n in names or []:
        n = " ".join(str(n or "").split()).strip(" ,;")
        words = {w.strip(".").lower() for w in n.split()}
        if not n or words & _ROLE_WORDS or n == n.lower() or not any(ch.isalpha() for ch in n):
            continue
        if n not in out:
            out.append(n)
    return out


@dataclass
class Passage:
    pid: str
    text: str
    score: float = 0.0


@dataclass
class Source:
    title: str
    url: Optional[str] = None
    doi: Optional[str] = None
    authors: List[str] = field(default_factory=list)
    year: Optional[int] = None
    venue: Optional[str] = None
    kind: str = "web"               # journal-article | preprint | conference-paper | book | encyclopedia | web | upload
    origin: str = "web"             # openalex | crossref | arxiv | semanticscholar | wikipedia | searxng | tavily | upload ...
    text: str = ""                  # abstract or extracted full text
    cited_by: Optional[int] = None
    is_retracted: Optional[bool] = None
    registry_verified: bool = False  # metadata confirmed in a scholarly registry (DOI / OpenAlex / arXiv id)
    query: str = ""
    sid: str = ""
    passages: List[Passage] = field(default_factory=list)
    relevance: float = 0.0
    coverage: float = 1.0
    anchor_cov: float = 1.0
    notes: List[Dict[str, Any]] = field(default_factory=list)

    # ------------------------------------------------------------------ helpers
    def key(self) -> str:
        if self.doi:
            return "doi:" + self.doi.lower()
        t = re.sub(r"[^a-z0-9]+", " ", (self.title or "").lower()).strip()
        return "title:" + t[:120] if t else "url:" + (self.url or "")

    def first_author_surname(self) -> str:
        if not self.authors:
            return ""
        a = self.authors[0].strip()
        if "," in a:
            return a.split(",")[0].strip()
        return a.split()[-1] if a.split() else a

    def credibility(self) -> float:
        """Transparent 0..1 heuristic. Shown to the user with its reasons."""
        return self.credibility_breakdown()["score"]

    def credibility_breakdown(self) -> Dict[str, Any]:
        reasons: List[str] = []
        if self.is_retracted:
            return {"score": 0.0, "reasons": ["Retracted publication"]}
        s = 0.35
        if self.kind in ("journal-article", "article", "review", "book-chapter", "book", "conference-paper", "proceedings-article"):
            s += 0.25; reasons.append("Scholarly publication type")
        elif self.kind == "preprint":
            s += 0.10; reasons.append("Preprint (not peer reviewed)")
        elif self.kind == "encyclopedia":
            s += 0.08; reasons.append("Encyclopedia (secondary)")
        elif self.kind == "upload":
            s += 0.15; reasons.append("Provided by you")
        if self.registry_verified:
            s += 0.15; reasons.append("Metadata confirmed in a scholarly registry")
        if self.cited_by:
            bonus = min(0.15, math.log10(1 + self.cited_by) * 0.05)
            s += bonus; reasons.append(f"Cited by {self.cited_by:,}")
        if self.url and re.search(r"\.(gov|edu)(/|$)|who\.int|nih\.gov|europa\.eu", self.url):
            s += 0.10; reasons.append("Institutional domain")
        if self.year:
            age = date.today().year - self.year
            if age > 25:
                s -= 0.05; reasons.append("Older than 25 years")
        return {"score": round(max(0.0, min(1.0, s)), 2), "reasons": reasons}

    def short_cite(self) -> str:
        au = self.first_author_surname() or (self.venue or "Source")
        if len(self.authors) == 2:
            au = f"{au} & {self.authors[1].split()[-1]}"
        elif len(self.authors) > 2:
            au = f"{au} et al."
        return f"{au}, {self.year or 'n.d.'}"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["credibility"] = self.credibility_breakdown()
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Source":
        d = dict(d)
        d.pop("credibility", None)
        d["passages"] = [Passage(**p) for p in d.get("passages", [])]
        return Source(**{k: v for k, v in d.items() if k in Source.__dataclass_fields__})


class Ledger:
    """Numbered, deduplicated set of sources. Essays may only cite ids in this ledger."""

    def __init__(self) -> None:
        self.sources: Dict[str, Source] = {}
        self._keys: Dict[str, str] = {}

    def __len__(self) -> int:
        return len(self.sources)

    def __iter__(self):
        return iter(self.sources.values())

    def get(self, sid: str) -> Optional[Source]:
        return self.sources.get(sid)

    def ids(self) -> List[str]:
        return list(self.sources.keys())

    def add(self, src: Source) -> Source:
        src.authors = clean_authors(src.authors)
        # registries return HTML entities ('Banking &amp; Management'); store plain text, escape only when rendering
        src.title = html.unescape(src.title or "").strip()
        src.venue = html.unescape(src.venue) if src.venue else src.venue
        src.text = html.unescape(src.text or "")
        k = src.key()
        if k in self._keys:
            existing = self.sources[self._keys[k]]
            if len(src.text) > len(existing.text):
                existing.text = src.text
            existing.registry_verified = existing.registry_verified or src.registry_verified
            return existing
        # fuzzy title dedupe (same paper from two registries)
        for sid, other in self.sources.items():
            if src.title and other.title and title_similarity(src.title, other.title) > 0.92:
                if src.doi and not other.doi:
                    other.doi = src.doi
                other.registry_verified = other.registry_verified or src.registry_verified
                if len(src.text) > len(other.text):
                    other.text = src.text
                return other
        sid = f"S{len(self.sources) + 1}"
        src.sid = sid
        self.sources[sid] = src
        self._keys[k] = sid
        return src

    def build_passages(self, query_hint: str = "", per_source: int = 4) -> None:
        for s in self.sources.values():
            body = normalize(s.text) or normalize(s.title)
            chunks = chunk_text(body, words=120, overlap=25)
            if not chunks:
                chunks = [s.title]
            if query_hint and len(chunks) > per_source:
                bm = BM25(chunks)
                order = [i for i, _ in bm.top(query_hint, per_source)]
                order.sort()
                chunks = [chunks[i] for i in order]
            s.passages = [Passage(pid=f"{s.sid}.p{i + 1}", text=c) for i, c in enumerate(chunks[:per_source])]

    def evidence_block(self, ids: Optional[List[str]] = None, max_chars: int = 900) -> str:
        """Render sources + passages for a prompt."""
        lines = []
        for sid in ids or self.ids():
            s = self.sources.get(sid)
            if not s:
                continue
            meta = f"[{sid}] {s.title} — {', '.join(s.authors[:3]) or 'n/a'} ({s.year or 'n.d.'}); {s.venue or s.origin}"
            lines.append(meta)
            for p in s.passages:
                lines.append(f"   ({p.pid}) {p.text[:max_chars]}")
        return "\n".join(lines)

    def to_list(self) -> List[Dict[str, Any]]:
        return [s.to_dict() for s in self.sources.values()]

    @staticmethod
    def from_list(items: List[Dict[str, Any]]) -> "Ledger":
        lg = Ledger()
        for d in items:
            s = Source.from_dict(d)
            lg.sources[s.sid] = s
            lg._keys[s.key()] = s.sid
        return lg
