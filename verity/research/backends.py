"""Search backends. Scholarly ones are free and key-less; web ones are optional/self-hosted."""
from __future__ import annotations

import contextvars
import html
import io
import os
import re
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional

import httpx

from verity.research.sources import Source
from verity.store import hosted

UA = "VerityStudio/1.0 (local research assistant; +https://github.com/brej-29/essay-writer-streamlit)"
TIMEOUT = httpx.Timeout(20.0, connect=10.0)


class _RetryClient(httpx.Client):
    """httpx client that backs off on 429 / 5xx (scholarly APIs rate-limit bursts)."""

    def get(self, url, **kw):  # type: ignore[override]
        import time as _t
        for attempt in range(4):
            r = super().get(url, **kw)
            if r.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
                return r
            wait = float(r.headers.get("retry-after", 0) or 0) or (0.8 * (2 ** attempt))
            _t.sleep(min(wait, 8))
        return r



# ---------------------------------------------------------------------------- per-session settings
# Research keys and URLs come from the current session first (set with `using_env`), then from the process
# environment (the operator's defaults). A ContextVar keeps two users' keys apart; copy_context() carries it
# into worker threads.
_ENV: contextvars.ContextVar = contextvars.ContextVar("verity_research_env", default=None)


def env(name: str, default: Optional[str] = None) -> Optional[str]:
    d = _ENV.get() or {}
    return d.get(name) or (None if hosted() else os.environ.get(name)) or default


@contextmanager
def using_env(values: Optional[Dict[str, str]]):
    token = _ENV.set({k: v for k, v in (values or {}).items() if v})
    try:
        yield
    finally:
        _ENV.reset(token)


def submit_ctx(ex, fn, *args):
    """ThreadPoolExecutor.submit that carries the caller's context (and so its session keys) into the thread."""
    ctx = contextvars.copy_context()
    return ex.submit(ctx.run, fn, *args)


def _client() -> httpx.Client:
    return _RetryClient(headers={"User-Agent": UA}, timeout=TIMEOUT, follow_redirects=True)


def _clean_doi(doi: Optional[str]) -> Optional[str]:
    if not doi:
        return None
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", doi.strip(), flags=re.I)
    return d.lower() or None


def _strip_tags(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", s or "")).strip()


# ------------------------------------------------------------------------------ OpenAlex

def _openalex_abstract(inv: Optional[Dict[str, List[int]]]) -> str:
    if not inv:
        return ""
    pos: Dict[int, str] = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def _openalex_params(extra: Dict) -> Dict:
    p = dict(extra)
    if env("OPENALEX_API_KEY"):
        p["api_key"] = env("OPENALEX_API_KEY")
    if env("VERITY_CONTACT_EMAIL"):
        p["mailto"] = env("VERITY_CONTACT_EMAIL")
    return p


def openalex_work_to_source(w: Dict, query: str = "") -> Source:
    loc = (w.get("primary_location") or {})
    venue = ((loc.get("source") or {}) or {}).get("display_name")
    kind = w.get("type") or "article"
    if kind == "article":
        kind = "journal-article"
    if kind == "posted-content" or (venue or "").lower().startswith("arxiv"):
        kind = "preprint"
    return Source(
        title=w.get("display_name") or w.get("title") or "",
        url=(loc.get("landing_page_url") or w.get("doi") or w.get("id")),
        doi=_clean_doi(w.get("doi")),
        authors=[(a.get("author") or {}).get("display_name", "") for a in (w.get("authorships") or [])][:12],
        year=w.get("publication_year"),
        venue=venue,
        kind=kind,
        origin="openalex",
        text=_openalex_abstract(w.get("abstract_inverted_index")),
        cited_by=w.get("cited_by_count"),
        is_retracted=bool(w.get("is_retracted")),
        registry_verified=True,
        query=query,
    )


def search_openalex(query: str, limit: int = 6) -> List[Source]:
    with _client() as c:
        r = c.get("https://api.openalex.org/works", params=_openalex_params({
            "search": query, "per-page": limit, "filter": "has_abstract:true,is_paratext:false"}))
        r.raise_for_status()
        return [openalex_work_to_source(w, query) for w in r.json().get("results", [])]


def search_openalex_titles(title: str, limit: int = 5) -> List[Source]:
    """Title-focused lookup used for reference checking (no abstract filter)."""
    clean = re.sub(r"[^\w\s-]", " ", title)[:250]
    with _client() as c:
        r = c.get("https://api.openalex.org/works", params=_openalex_params({
            "filter": f"title.search:{clean}", "per-page": limit}))
        r.raise_for_status()
        return [openalex_work_to_source(w) for w in r.json().get("results", [])]


# ------------------------------------------------------------------------------ Crossref

def crossref_item_to_source(it: Dict, query: str = "") -> Source:
    authors = []
    for a in it.get("author", []) or []:
        name = " ".join(x for x in [a.get("given"), a.get("family")] if x) or a.get("name", "")
        if name:
            authors.append(name)
    year = None
    for k in ("issued", "published-print", "published-online", "created"):
        dp = (it.get(k) or {}).get("date-parts") or []
        if dp and dp[0] and dp[0][0]:
            year = int(dp[0][0]); break
    retracted = False
    for u in (it.get("updated-by") or []) + (it.get("update-to") or []):
        if "retract" in (u.get("type") or "").lower():
            retracted = True
    title = (it.get("title") or [""])[0]
    sub = (it.get("subtitle") or [""])[0] if it.get("subtitle") else ""
    if sub and sub.lower() not in title.lower():
        title = f"{title}: {sub}"
    return Source(
        title=_strip_tags(title),
        url=it.get("URL"),
        doi=_clean_doi(it.get("DOI")),
        authors=authors[:12],
        year=year,
        venue=(it.get("container-title") or [None])[0],
        kind=it.get("type") or "journal-article",
        origin="crossref",
        text=_strip_tags(it.get("abstract") or ""),
        cited_by=it.get("is-referenced-by-count"),
        is_retracted=retracted,
        registry_verified=True,
        query=query,
    )


def search_crossref(query: str, limit: int = 6) -> List[Source]:
    with _client() as c:
        r = c.get("https://api.crossref.org/works", params={
            "query.bibliographic": query, "rows": limit,
            "select": "DOI,title,subtitle,author,issued,container-title,type,abstract,is-referenced-by-count,URL,update-to,updated-by,score"})
        r.raise_for_status()
        items = r.json().get("message", {}).get("items", [])
        return [crossref_item_to_source(it, query) for it in items]


# ------------------------------------------------------------------------------ arXiv

def search_arxiv(query: str, limit: int = 5) -> List[Source]:
    with _client() as c:
        r = c.get("https://export.arxiv.org/api/query", params={
            "search_query": f"all:{query}", "max_results": limit, "sortBy": "relevance"})
        r.raise_for_status()
    ns = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring(r.text)
    out = []
    for e in root.findall("a:entry", ns):
        aid = (e.findtext("a:id", default="", namespaces=ns) or "").strip()
        doi = e.findtext("arxiv:doi", default=None, namespaces=ns)
        arx = aid.rsplit("/abs/", 1)[-1]
        arx_base = re.sub(r"v\d+$", "", arx)
        out.append(Source(
            title=re.sub(r"\s+", " ", e.findtext("a:title", default="", namespaces=ns)).strip(),
            url=aid, doi=_clean_doi(doi) or f"10.48550/arxiv.{arx_base}".lower(),
            authors=[a.findtext("a:name", default="", namespaces=ns) for a in e.findall("a:author", ns)][:12],
            year=int((e.findtext("a:published", default="0000", namespaces=ns) or "0000")[:4]) or None,
            venue="arXiv", kind="preprint", origin="arxiv",
            text=re.sub(r"\s+", " ", e.findtext("a:summary", default="", namespaces=ns)).strip(),
            registry_verified=True, query=query,
        ))
    return out


# ------------------------------------------------------------------------------ Semantic Scholar

def search_semantic_scholar(query: str, limit: int = 5) -> List[Source]:
    headers = {}
    if env("S2_API_KEY"):
        headers["x-api-key"] = env("S2_API_KEY")
    with _client() as c:
        r = c.get("https://api.semanticscholar.org/graph/v1/paper/search", headers=headers, params={
            "query": query, "limit": limit,
            "fields": "title,abstract,year,authors,venue,externalIds,citationCount,url,publicationTypes"})
        r.raise_for_status()
    out = []
    for p in r.json().get("data", []) or []:
        if not p.get("abstract"):
            continue
        ext = p.get("externalIds") or {}
        types = p.get("publicationTypes") or []
        out.append(Source(
            title=p.get("title") or "", url=p.get("url"), doi=_clean_doi(ext.get("DOI")),
            authors=[a.get("name", "") for a in p.get("authors") or []][:12], year=p.get("year"),
            venue=p.get("venue") or None, kind="journal-article" if "JournalArticle" in types else "conference-paper" if "Conference" in types else "article",
            origin="semanticscholar", text=p.get("abstract") or "", cited_by=p.get("citationCount"),
            registry_verified=True, query=query))
    return out


# ------------------------------------------------------------------------------ Wikipedia

def search_wikipedia(query: str, limit: int = 3) -> List[Source]:
    with _client() as c:
        r = c.get("https://en.wikipedia.org/w/api.php", params={
            "action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": limit})
        r.raise_for_status()
        titles = [h["title"] for h in r.json().get("query", {}).get("search", [])]
        if not titles:
            return []
        r2 = c.get("https://en.wikipedia.org/w/api.php", params={
            "action": "query", "prop": "extracts|info", "explaintext": 1, "exintro": 0, "exchars": 6000,
            "inprop": "url", "titles": "|".join(titles), "format": "json"})
        r2.raise_for_status()
    out = []
    for page in r2.json().get("query", {}).get("pages", {}).values():
        out.append(Source(title=page.get("title", ""), url=page.get("fullurl"), venue="Wikipedia",
                          kind="encyclopedia", origin="wikipedia", text=page.get("extract", ""), query=query))
    return out


# ------------------------------------------------------------------------------ Web (optional)

def fetch_page_text(url: str, max_chars: int = 20000) -> str:
    with _client() as c:
        r = c.get(url)
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if "pdf" in ctype or url.lower().endswith(".pdf"):
            return pdf_bytes_to_text(r.content)[:max_chars]
        body = r.text
    try:
        import trafilatura  # optional, better extraction
        txt = trafilatura.extract(body) or ""
        if txt:
            return txt[:max_chars]
    except Exception:
        pass
    body = re.sub(r"(?is)<(script|style|nav|footer|header|aside|noscript)[^>]*>.*?</\1>", " ", body)
    paras = re.findall(r"(?is)<p[^>]*>(.*?)</p>", body)
    text = "\n".join(_strip_tags(p) for p in paras if len(_strip_tags(p)) > 40)
    return (text or _strip_tags(body))[:max_chars]


def search_searxng(query: str, limit: int = 5) -> List[Source]:
    base = env("SEARXNG_URL", "http://localhost:8888")
    with _client() as c:
        r = c.get(f"{base.rstrip('/')}/search", params={"q": query, "format": "json"})
        r.raise_for_status()
    out = []
    for res in r.json().get("results", [])[:limit]:
        out.append(Source(title=res.get("title", ""), url=res.get("url"), kind="web", origin="searxng",
                          text=res.get("content", ""), query=query))
    return out


def search_tavily(query: str, limit: int = 5) -> List[Source]:
    key = env("TAVILY_API_KEY")
    if not key:
        raise RuntimeError("TAVILY_API_KEY not set")
    with _client() as c:
        r = c.post("https://api.tavily.com/search", json={
            "api_key": key, "query": query, "max_results": limit, "include_raw_content": False})
        r.raise_for_status()
    return [Source(title=x.get("title", ""), url=x.get("url"), kind="web", origin="tavily",
                   text=x.get("content", ""), query=query) for x in r.json().get("results", [])]


def search_brave(query: str, limit: int = 5) -> List[Source]:
    key = env("BRAVE_API_KEY")
    if not key:
        raise RuntimeError("BRAVE_API_KEY not set")
    with _client() as c:
        r = c.get("https://api.search.brave.com/res/v1/web/search", params={"q": query, "count": limit},
                  headers={"X-Subscription-Token": key, "Accept": "application/json"})
        r.raise_for_status()
    return [Source(title=x.get("title", ""), url=x.get("url"), kind="web", origin="brave",
                   text=_strip_tags(x.get("description", "")), query=query)
            for x in (r.json().get("web", {}) or {}).get("results", [])]


# ------------------------------------------------------------------------------ uploads / BYO sources

def pdf_bytes_to_text(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def docx_bytes_to_text(data: bytes) -> str:
    import docx
    d = docx.Document(io.BytesIO(data))
    return "\n".join(p.text for p in d.paragraphs)


def file_to_text(name: str, data: bytes) -> str:
    n = name.lower()
    if n.endswith(".pdf"):
        return pdf_bytes_to_text(data)
    if n.endswith(".docx"):
        return docx_bytes_to_text(data)
    return data.decode("utf-8", errors="replace")


def upload_to_source(name: str, data: bytes) -> Source:
    text = file_to_text(name, data)
    first = next((ln.strip() for ln in text.splitlines() if len(ln.strip()) > 8), name)
    return Source(title=first[:160], url=None, kind="upload", origin="upload", text=text, venue=f"Uploaded: {name}")


def resolve_doi(doi: str) -> Optional[Source]:
    doi = _clean_doi(doi)
    if not doi:
        return None
    with _client() as c:
        r = c.get(f"https://api.crossref.org/works/{doi}")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        src = crossref_item_to_source(r.json().get("message", {}))
    if not src.text:
        try:
            with _client() as c:
                r = c.get(f"https://api.openalex.org/works/doi:{doi}", params=_openalex_params({}))
                if r.status_code == 200:
                    oa = openalex_work_to_source(r.json())
                    src.text = oa.text
                    src.is_retracted = src.is_retracted or oa.is_retracted
        except Exception:
            pass
    return src


BACKENDS: Dict[str, Dict] = {
    "openalex": {"label": "OpenAlex", "fn": search_openalex, "group": "scholarly", "free": True,
                 "desc": "250M+ scholarly works with abstracts, citation counts and retraction flags."},
    "crossref": {"label": "Crossref", "fn": search_crossref, "group": "scholarly", "free": True,
                 "desc": "The DOI registry. Authoritative publication metadata."},
    "arxiv": {"label": "arXiv", "fn": search_arxiv, "group": "scholarly", "free": True,
              "desc": "Preprints in physics, CS, maths, biology, economics."},
    "semanticscholar": {"label": "Semantic Scholar", "fn": search_semantic_scholar, "group": "scholarly", "free": True,
                        "desc": "AI2's paper index. Rate-limited without a key (S2_API_KEY)."},
    "wikipedia": {"label": "Wikipedia", "fn": search_wikipedia, "group": "reference", "free": True,
                  "desc": "Background and definitions (secondary source)."},
    "searxng": {"label": "SearXNG (local)", "fn": search_searxng, "group": "web", "free": True,
                "desc": "Your own private meta-search engine (SEARXNG_URL)."},
    "tavily": {"label": "Tavily", "fn": search_tavily, "group": "web", "free": False,
               "desc": "Hosted web search for agents (TAVILY_API_KEY)."},
    "brave": {"label": "Brave Search", "fn": search_brave, "group": "web", "free": False,
              "desc": "Independent web index (BRAVE_API_KEY)."},
}

SearchFn = Callable[[str, int], List[Source]]
