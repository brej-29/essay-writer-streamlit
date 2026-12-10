"""Dependency-free text utilities: sentence splitting, tokenizing, chunking, BM25, similarity."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from typing import Dict, Iterable, List, Sequence, Tuple

STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below between
both but by can could did do does doing down during each few for from further had has have having he her
here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not
now of off on once only or other our ours ourselves out over own same she should so some such than that the
their theirs them themselves then there these they this those through to too under until up very was we were
what when where which while who whom why will with would you your yours yourself yourselves also may might
must shall upon within without however therefore thus although though yet one two many much
""".split())

CITE_RE = re.compile(r"\[(S\d+(?:\s*[,;]\s*S\d+)*)\]")
_ABBREV = ("e.g.", "i.e.", "et al.", "etc.", "vs.", "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "Fig.", "No.",
           "U.S.", "U.K.", "approx.", "cf.", "Jr.", "Sr.", "St.", "Inc.", "Ltd.", "Co.", "pp.", "vol.")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str, keep_stop: bool = False) -> List[str]:
    toks = re.findall(r"[a-z0-9]+(?:[.'][a-z0-9]+)*", (text or "").lower())
    if keep_stop:
        return toks
    return [t for t in toks if t not in STOPWORDS and len(t) > 1]


def numbers_in(text: str) -> List[str]:
    """Numeric facts in a sentence (percentages, years, counts). Citation ids are excluded."""
    clean = CITE_RE.sub(" ", text or "")
    nums = re.findall(r"\d+(?:[.,]\d+)*%?", clean)
    out = []
    for n in nums:
        n2 = n.replace(",", "")
        if n2.rstrip("%") in {"1", "2", "3"} and not n2.endswith("%"):
            continue  # tiny ordinals rarely matter
        out.append(n2)
    return out


def split_sentences(text: str) -> List[str]:
    """Split prose into sentences, keeping trailing citation markers with their sentence."""
    if not text:
        return []
    protected = text
    for i, ab in enumerate(_ABBREV):
        protected = protected.replace(ab, ab.replace(".", f"\u0000{i}\u0000"))
    # Split on . ! ? (plus any closing quote and trailing [S#] marker) followed by a capital,
    # quote or digit; newlines always end a sentence.
    sentences: List[str] = []
    buf = ""
    for chunk in re.split(r"(\n+)", protected):
        if chunk.startswith("\n"):
            if buf.strip():
                sentences.append(buf.strip())
            buf = ""
            continue
        pos = 0
        for m in re.finditer(r"[.!?](?:[\"'”)]*)(\s*\[S\d+(?:\s*[,;]\s*S\d+)*\])?(?=\s+[A-Z\"'“(\d]|\s*$)", chunk):
            end = m.end()
            buf += chunk[pos:end]
            if buf.strip():
                sentences.append(buf.strip())
            buf = ""
            pos = end
        buf += chunk[pos:]
    if buf.strip():
        sentences.append(buf.strip())

    def restore(s: str) -> str:
        for i, ab in enumerate(_ABBREV):
            s = s.replace(ab.replace(".", f"\u0000{i}\u0000"), ab)
        return s

    return [restore(s) for s in sentences if restore(s).strip()]


def cited_ids(sentence: str) -> List[str]:
    ids: List[str] = []
    for m in CITE_RE.finditer(sentence):
        for part in re.split(r"[,;]", m.group(1)):
            p = part.strip()
            if p and p not in ids:
                ids.append(p)
    return ids


def strip_citations(text: str) -> str:
    return re.sub(r"\s+([.,;:!?])", r"\1", CITE_RE.sub("", text or "")).strip()


def chunk_text(text: str, words: int = 140, overlap: int = 30) -> List[str]:
    toks = (text or "").split()
    if not toks:
        return []
    if len(toks) <= words:
        return [" ".join(toks)]
    out, i = [], 0
    while i < len(toks):
        out.append(" ".join(toks[i:i + words]))
        if i + words >= len(toks):
            break
        i += words - overlap
    return out


def stem(t: str) -> str:
    """Very light English suffix stripping (plurals, -ing, -ed) so 'smartphones' matches 'smartphone'."""
    if len(t) <= 4 or t.isdigit():
        return t
    if t.endswith("ies") and len(t) > 5:
        return t[:-3] + "y"
    if t.endswith(("sses", "shes", "ches", "xes")):
        return t[:-2]
    if t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    if t.endswith("ing") and len(t) > 6:
        return t[:-3]
    if t.endswith("ed") and len(t) > 5:
        return t[:-2]
    return t


def stems(text: str) -> List[str]:
    return [stem(t) for t in tokens(text)]


# Words too common across topics to signal relevance on their own (weighted down in topic coverage).
GENERIC = set(stems("""
school schools day days people person student students study studies effect effects impact impacts use uses using
time year years education research health new world life work role case cases way ways evidence analysis review
approach approaches system systems level levels group groups factor factors issue issues question questions
change changes development problem problems policy policies model models data result results public social
child children young adult adults among across within between high low good bad better best essay argument
position take should whether toward towards actually really truly ordinary normal regular usual typical common
compared compare versus vs than more less worse whole overall better worth matter matters important real
hurt hurts harm harms help helps improve improves affect affects increase increases reduce reduces boost boosts
cause causes lead leads influence influences good bad
say says said tell tells know known think thought literature effectiveness effective explain explainer get gets
"""))


class BM25:
    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.docs_tokens = [stems(d) for d in docs]
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.avgdl = (sum(len(d) for d in self.docs_tokens) / self.N) if self.N else 0.0
        df: Counter = Counter()
        for d in self.docs_tokens:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.tf = [Counter(d) for d in self.docs_tokens]

    def score(self, query: str) -> List[float]:
        q = stems(query)
        scores = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs_tokens[i]) or 1
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                f = tf[t]
                s += self.idf.get(t, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            scores.append(s)
        return scores

    def top(self, query: str, k: int = 5) -> List[Tuple[int, float]]:
        sc = self.score(query)
        return sorted(((i, s) for i, s in enumerate(sc)), key=lambda x: -x[1])[:k]


def overlap_score(claim: str, passage: str) -> float:
    """Share of the claim's content words present in the passage (0..1), with light stemming."""
    def stem(t: str) -> str:
        for suf in ("ingly", "edly", "ing", "ed", "es", "s", "ly"):
            if len(t) > len(suf) + 3 and t.endswith(suf):
                return t[: -len(suf)]
        return t
    c = {stem(t) for t in tokens(strip_citations(claim))}
    if not c:
        return 0.0
    p = {stem(t) for t in tokens(passage)}
    return len(c & p) / len(c)


def title_similarity(a: str, b: str) -> float:
    na = " ".join(tokens(a, keep_stop=True))
    nb = " ".join(tokens(b, keep_stop=True))
    if not na or not nb:
        return 0.0
    short, long_ = sorted([na, nb], key=len)
    if len(short.split()) >= 2 and long_.startswith(short + " ") and len(short) >= 0.35 * len(long_):
        return 0.92  # main title vs. title + subtitle
    seq = SequenceMatcher(None, na, nb).ratio()
    sa, sb = set(na.split()), set(nb.split())
    jac = len(sa & sb) / max(1, len(sa | sb))
    return max(seq, jac)


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", strip_citations(text or "")))


def dedupe_keep_order(items: Iterable[str]) -> List[str]:
    seen, out = set(), []
    for x in items:
        k = x.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(x.strip())
    return out


def fuzzy_find(needle: str, haystack: str) -> Tuple[int, int, float]:
    """Locate `needle` (an LLM-quoted span) inside `haystack`. Returns (start, end, ratio)."""
    if not needle or not haystack:
        return -1, -1, 0.0
    idx = haystack.find(needle)
    if idx >= 0:
        return idx, idx + len(needle), 1.0
    low_h, low_n = haystack.lower(), needle.lower().strip(" .\"'")
    idx = low_h.find(low_n)
    if idx >= 0:
        return idx, idx + len(low_n), 0.98
    sm = SequenceMatcher(None, low_h, low_n, autojunk=False)
    m = sm.find_longest_match(0, len(low_h), 0, len(low_n))
    if m.size >= max(12, int(len(low_n) * 0.6)):
        start = max(0, m.a - m.b)
        end = min(len(haystack), start + len(low_n))
        return start, end, m.size / max(1, len(low_n))
    return -1, -1, 0.0


def cosine_counts(a: Dict[str, float], b: Dict[str, float]) -> float:
    keys = set(a) | set(b)
    dot = sum(a.get(k, 0) * b.get(k, 0) for k in keys)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0
