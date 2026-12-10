"""Deterministic writing metrics and a style linter. No model needed: these numbers are reproducible."""
from __future__ import annotations

import re
import statistics
from collections import Counter
from typing import Any, Dict, List, Tuple

from verity.textutil import split_sentences, tokens

HEDGES = set("""may might could perhaps possibly probably likely suggest suggests suggested appear appears seem seems
arguably generally typically somewhat relatively potentially tend tends indicate indicates""".split())
FILLERS = ["very", "really", "basically", "actually", "literally", "just", "quite", "totally", "extremely", "simply",
           "definitely", "certainly", "obviously", "clearly", "in order to", "the fact that", "a lot of", "kind of",
           "sort of", "due to the fact that", "at this point in time", "in today's society", "since the dawn of time",
           "it is important to note that", "it goes without saying", "needless to say", "in conclusion"]
CLICHES = ["in today's world", "in today's society", "since the dawn of time", "at the end of the day", "think outside the box",
           "game changer", "game-changer", "low-hanging fruit", "plays a crucial role", "plays a vital role", "a double-edged sword",
           "in this day and age", "only time will tell", "the tip of the iceberg", "delve into", "tapestry", "navigate the complexities",
           "ever-evolving", "a testament to", "in the realm of", "unlock the potential", "it's worth noting"]
WEAK_VERBS = re.compile(r"\b(is|are|was|were|be|been|being)\s+(\w+ed|\w+en)\b", re.I)
NOMINAL = re.compile(r"\b\w{4,}(tion|sion|ment|ness|ance|ence|ity)s?\b", re.I)
FIRST_PERSON = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
SECOND_PERSON = {"you", "your", "yours"}
TRANSITIONS = ["however", "therefore", "moreover", "furthermore", "consequently", "in contrast", "for example",
               "for instance", "as a result", "similarly", "nevertheless", "thus", "meanwhile", "in addition", "specifically"]


def syllables(word: str) -> int:
    w = word.lower().strip(".,;:!?\"'()")
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def mtld(toks: List[str], threshold: float = 0.72) -> float:
    """Measure of Textual Lexical Diversity (length-robust)."""
    def one_pass(seq: List[str]) -> float:
        factors, types, count = 0.0, set(), 0
        for t in seq:
            count += 1
            types.add(t)
            if len(types) / count <= threshold:
                factors += 1
                types, count = set(), 0
        if count:
            factors += (1 - len(types) / count) / (1 - threshold) if count else 0
        return len(seq) / factors if factors else float(len(seq))
    if len(toks) < 10:
        return 0.0
    return (one_pass(toks) + one_pass(toks[::-1])) / 2


def metrics(text: str) -> Dict[str, Any]:
    text = text or ""
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip() and not p.strip().startswith("#")]
    sents = [s for s in split_sentences(re.sub(r"^#+.*$", "", text, flags=re.M)) if len(s.split()) >= 2]
    words_all = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    n_words = len(words_all) or 1
    lens = [len(re.findall(r"[A-Za-z][A-Za-z'-]*", s)) for s in sents] or [0]
    toks_all = tokens(text, keep_stop=True)
    syl = sum(syllables(w) for w in words_all)
    n_sent = max(1, len(sents))
    flesch = 206.835 - 1.015 * (n_words / n_sent) - 84.6 * (syl / n_words)
    fk_grade = 0.39 * (n_words / n_sent) + 11.8 * (syl / n_words) - 15.59
    low = text.lower()
    passive = sum(1 for s in sents if WEAK_VERBS.search(s))
    hedges = sum(1 for t in toks_all if t in HEDGES)
    fillers = sum(len(re.findall(rf"\b{re.escape(f)}\b", low)) for f in FILLERS)
    cliches = sum(len(re.findall(rf"\b{re.escape(c)}\b", low)) for c in CLICHES)
    fp = sum(1 for t in toks_all if t in FIRST_PERSON)
    sp = sum(1 for t in toks_all if t in SECOND_PERSON)
    trans = sum(len(re.findall(rf"\b{re.escape(t)}\b", low)) for t in TRANSITIONS)
    content = tokens(text)
    ttr_div = min(1.0, mtld(content) / 100) if content else 0.0
    para_sents = [len(split_sentences(p)) for p in paragraphs] or [0]
    starts = Counter((s.split()[0].lower() if s.split() else "") for s in sents)
    repeated_starts = sum(c for w, c in starts.items() if c >= 3 and w)
    return {
        "words": len(words_all), "sentences": len(sents), "paragraphs": len(paragraphs),
        "avg_sentence_len": round(statistics.mean(lens), 1),
        "sentence_len_sd": round(statistics.pstdev(lens), 1) if len(lens) > 1 else 0.0,
        "longest_sentence": max(lens),
        "flesch": round(flesch, 1), "grade_level": round(fk_grade, 1),
        "passive_pct": round(100 * passive / n_sent, 1),
        "hedge_rate": round(100 * hedges / n_words, 2),
        "filler_rate": round(100 * fillers / n_words, 2),
        "cliches": cliches,
        "first_person_pct": round(100 * fp / n_words, 2),
        "second_person_pct": round(100 * sp / n_words, 2),
        "transition_rate": round(100 * trans / n_sent, 1),
        "lexical_diversity": round(ttr_div, 3),
        "nominalization_rate": round(100 * len(NOMINAL.findall(text)) / n_words, 2),
        "avg_paragraph_sents": round(statistics.mean(para_sents), 1),
        "repeated_openers": repeated_starts,
    }


METRIC_INFO = {
    "avg_sentence_len": ("Avg sentence length", "words", "Long averages tire readers; very short ones feel choppy."),
    "sentence_len_sd": ("Sentence rhythm (variation)", "sd", "Varied lengths create rhythm. Under 4 reads monotonous."),
    "flesch": ("Reading ease (Flesch)", "0-100", "Higher is easier. Blogs ~60-80, academic ~20-45."),
    "grade_level": ("Grade level", "US grade", "Flesch-Kincaid grade needed to read it comfortably."),
    "passive_pct": ("Passive sentences", "%", "Passive voice hides who acts. Useful sometimes; often weakens prose."),
    "hedge_rate": ("Hedging", "per 100 words", "Calibrated hedging is good in academic writing, a crutch elsewhere."),
    "filler_rate": ("Filler words", "per 100 words", "'very', 'really', 'in order to'... usually cuttable."),
    "first_person_pct": ("First person", "per 100 words", "'I/we'. Expected in blogs, limited in academic prose."),
    "lexical_diversity": ("Vocabulary range", "MTLD/100", "How varied your word choice is (length-robust)."),
    "nominalization_rate": ("Nominalizations", "per 100 words", "'-tion/-ment' nouns make prose abstract and heavy."),
    "avg_paragraph_sents": ("Paragraph length", "sentences", "Blogs: 1-4; essays: 4-8."),
    "transition_rate": ("Transitions", "per 100 sentences", "Signposts that connect ideas."),
}


HIGHER_IS_FINE = {"lexical_diversity", "sentence_len_sd"}


def target_fit(m: Dict[str, Any], targets: Dict[str, Tuple[float, float]]) -> Dict[str, Dict[str, Any]]:
    out = {}
    for k, (lo, hi) in targets.items():
        v = m.get(k)
        if v is None:
            continue
        if lo <= v <= hi or (k in HIGHER_IS_FINE and v > hi):
            status, dist = "on_target", 0.0
        else:
            dist = (lo - v) if v < lo else (v - hi)
            status = "low" if v < lo else "high"
        span = max(1e-6, hi - lo)
        fit = max(0.0, 1 - dist / (span * 1.5))
        out[k] = {"value": v, "lo": lo, "hi": hi, "status": status, "fit": round(fit, 2)}
    return out


def lint(text: str) -> List[Dict[str, Any]]:
    """Deterministic issues with exact character spans (for inline highlighting)."""
    issues: List[Dict[str, Any]] = []
    low = text.lower()

    def add(start: int, end: int, kind: str, msg: str, sev: str = "low") -> None:
        issues.append({"start": start, "end": end, "type": kind, "message": msg, "severity": sev, "source": "linter"})

    for phrase in CLICHES:
        for m in re.finditer(rf"\b{re.escape(phrase)}\b", low):
            add(m.start(), m.end(), "style", f"Cliché / AI-tell: '{phrase}'. Say it in your own concrete words.", "medium")
    for phrase in FILLERS:
        if phrase in CLICHES:
            continue
        for m in re.finditer(rf"\b{re.escape(phrase)}\b", low):
            add(m.start(), m.end(), "concision", f"Filler: '{phrase}' can usually be cut or made specific.")
    for m in WEAK_VERBS.finditer(text):
        add(m.start(), m.end(), "style", "Possible passive voice. Who does the action? Consider an active verb.")
    pos = 0
    for s in split_sentences(text):
        idx = text.find(s, pos)
        if idx < 0:
            continue
        pos = idx + len(s)
        n = len(s.split())
        if n > 38:
            add(idx, idx + len(s), "clarity", f"Very long sentence ({n} words). Split it or tighten it.", "medium")
    for m in re.finditer(r"\b(\w{4,})\b(?:\W+\w+){0,6}?\W+\b\1\b", text, re.I):
        w = m.group(1).lower()
        if w not in {"that", "this", "with", "have", "from", "were", "their", "there", "which", "about"}:
            add(m.start(), m.end(), "style", f"Repeated word '{w}' in close succession.")
    issues.sort(key=lambda x: x["start"])
    # remove overlaps (keep first)
    cleaned, last_end = [], -1
    for it in issues:
        if it["start"] >= last_end:
            cleaned.append(it)
            last_end = it["end"]
    return cleaned
