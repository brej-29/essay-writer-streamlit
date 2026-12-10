"""Turn internal [S#] markers into a citation style and build the bibliography."""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

from verity.research.sources import Ledger, Source
from verity.textutil import CITE_RE


def _surname(name: str) -> str:
    name = name.strip()
    if "," in name:
        return name.split(",")[0].strip()
    return name.split()[-1] if name.split() else name


def _initials(name: str) -> str:
    parts = name.replace(",", " ").split()
    if len(parts) <= 1:
        return ""
    given = parts[:-1] if "," not in name else parts[1:]
    return " ".join(p[0] + "." for p in given if p)


def _authors_apa(a: List[str]) -> str:
    if not a:
        return ""
    fm = [f"{_surname(x)}, {_initials(x)}".strip(", ") for x in a[:20]]
    if len(fm) == 1:
        return fm[0]
    return ", ".join(fm[:-1]) + ", & " + fm[-1]


def _authors_mla(a: List[str]) -> str:
    if not a:
        return ""
    first = a[0]
    first_fmt = f"{_surname(first)}, {' '.join(first.split()[:-1])}".strip(", ")
    if len(a) == 1:
        return first_fmt
    if len(a) == 2:
        return f"{first_fmt}, and {a[1]}"
    return f"{first_fmt}, et al"


def _doi_url(s: Source) -> str:
    return f"https://doi.org/{s.doi}" if s.doi else (s.url or "")


def format_reference(s: Source, style: str, n: int = 0) -> str:
    year = s.year or "n.d."
    link = _doi_url(s)
    venue = s.venue or ""
    t = (s.title or "Untitled").rstrip(". ")
    ends = t[-1:] in "?!"
    tp = t if ends else t + "."          # 'Mobility?' not 'Mobility?.'
    tc = t if ends else t + ","
    if style in ("APA", "Inline links"):
        au = _authors_apa(s.authors) or venue or "Anonymous"
        return f"{au} ({year}). {tp} {('*' + venue + '*. ') if venue else ''}{link}".strip()
    if style == "Harvard":
        au = _authors_apa(s.authors).replace(", &", " and") or "Anonymous"
        return f"{au} ({year}) '{s.title}', {('*' + venue + '*. ') if venue else ''}{('Available at: ' + link) if link else ''}".strip()
    if style == "MLA":
        au = _authors_mla(s.authors)
        return f"{au + '. ' if au else ''}\"{tp}\" {('*' + venue + '*, ') if venue else ''}{year}{', ' + link if link else ''}."
    if style == "Chicago":
        au = ", ".join(s.authors[:3]) + (" et al." if len(s.authors) > 3 else "")
        return f"{au + '. ' if au else ''}{year}. \"{tp}\" {('*' + venue + '*. ') if venue else ''}{link}".strip()
    if style == "IEEE":
        au = ", ".join(f"{_initials(x)} {_surname(x)}".strip() for x in s.authors[:6]) + (" et al." if len(s.authors) > 6 else "")
        return f"[{n}] {au + ', ' if au else ''}\"{tc}\" {('*' + venue + '*, ') if venue else ''}{year}.{(' ' + link) if link else ''}"
    return f"{s.title} ({year}) {link}"


def _in_text(s: Source, style: str, n: int) -> str:
    au = s.first_author_surname() or (s.venue or "Source")
    if len(s.authors) == 2:
        au2 = f"{au} & {_surname(s.authors[1])}" if style in ("APA",) else f"{au} and {_surname(s.authors[1])}"
    elif len(s.authors) > 2:
        au2 = f"{au} et al."
    else:
        au2 = au
    y = s.year or "n.d."
    if style == "APA":
        return f"{au2}, {y}"
    if style == "Harvard":
        return f"{au2} {y}"
    if style == "MLA":
        return au2
    if style == "Chicago":
        return f"{au2} {y}"
    if style == "IEEE":
        return str(n)
    return f"{au2} {y}"


def render_citations(markdown: str, ledger: Ledger, style: str) -> Tuple[str, List[str]]:
    """Replace [S#] markers. Returns (rendered markdown, ordered list of cited sids)."""
    order: List[str] = []
    for m in CITE_RE.finditer(markdown):
        for sid in re.split(r"\s*[,;]\s*", m.group(1)):
            if ledger.get(sid) and sid not in order:
                order.append(sid)
    num = {sid: i + 1 for i, sid in enumerate(order)}

    def repl(m: re.Match) -> str:
        ids = [x for x in re.split(r"\s*[,;]\s*", m.group(1)) if ledger.get(x)]
        if not ids:
            return ""
        if style == "IEEE":
            return "[" + ", ".join(str(num[i]) for i in ids) + "]"
        if style == "Inline links":
            return " (" + "; ".join(f"[{_in_text(ledger.get(i), style, num[i])}]({_doi_url(ledger.get(i)) or '#'})" for i in ids) + ")"
        return " (" + "; ".join(_in_text(ledger.get(i), style, num[i]) for i in ids) + ")"

    out = CITE_RE.sub(repl, markdown)
    out = re.sub(r"\s+\(", " (", out)
    out = re.sub(r"\s+([.,;:])", r"\1", out)
    return out, order


def bibliography(ledger: Ledger, order: List[str], style: str) -> List[str]:
    srcs = [ledger.get(s) for s in order if ledger.get(s)]
    if style in ("APA", "Harvard", "MLA", "Chicago", "Inline links"):
        srcs = sorted(srcs, key=lambda s: (s.first_author_surname() or s.title).lower())
        return [format_reference(s, style) for s in srcs]
    return [format_reference(s, style, i + 1) for i, s in enumerate(srcs)]


def heading_for(style: str) -> str:
    return {"MLA": "Works Cited", "Chicago": "Bibliography", "IEEE": "References"}.get(style, "References")


def final_markdown(markdown: str, ledger: Ledger, style: str) -> Tuple[str, List[str]]:
    body, order = render_citations(markdown, ledger, style)
    refs = bibliography(ledger, order, style)
    if refs:
        body = body.rstrip() + f"\n\n## {heading_for(style)}\n\n" + "\n\n".join(refs) + "\n"
    return body, order
