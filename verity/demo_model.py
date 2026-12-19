"""Deterministic offline model used by the "Demo (offline)" provider.

It is NOT a language model: it writes extractively from retrieved evidence, so you can explore the
whole app with no key and no GPU. To demonstrate the verifier it deliberately plants one unsupported
statistic and one uncited factual claim in the first draft. Those are labelled in the docs and are
expected to be caught and repaired.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from verity.styles import mode as get_mode
from verity.coach.stylometry import METRIC_INFO
from verity.textutil import STOPWORDS, split_sentences, tokens

PLANTED_STAT = "Some estimates suggest that 87% of researchers now consider this question settled"
PLANTED_UNCITED = "Interest in this topic has grown by roughly 40 percent since 2015."


def _short_topic(topic: str, n: int = 8) -> str:
    topic = re.split(r"(?<=[?.!])\s", topic.strip(), maxsplit=1)[0]  # first sentence only
    words = re.findall(r"[A-Za-z0-9'-]+", topic)
    return " ".join(words[:n]) or "the topic"


_FILLER = set("actually really truly ordinary take position argue argumentative essay better worse than compared versus "
              "whether discuss explain".split())


def _kw(topic: str, n: int = 6) -> str:
    """Search-engine style keywords: the topic's first sentence without stopwords or instruction filler."""
    first = re.split(r"(?<=[?.!])\s", re.sub(r"^[^:]{2,40}:\s*", "", topic.strip()), maxsplit=1)[0]
    kws = [t for t in tokens(first) if t not in _FILLER]
    return " ".join(kws[:n]) or topic[:40]


def _first_sentence(text: str, min_words: int = 8) -> str:
    for s in split_sentences(text):
        if len(s.split()) >= min_words and not s.endswith("?"):
            return s
    return text[:200]


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def demo_respond(purpose: str, system: str, user: str, ctx: Dict[str, Any]) -> str:
    p = purpose.split(":repair")[0]
    topic = re.sub(r"^[^:]{2,40}:\s*", "", ctx.get("topic") or "the topic")
    if purpose.endswith(":repair"):
        return "{}"
    if p == "ping":
        return "ready"

    if p == "brief":
        t = _short_topic(re.sub(r"^[^:]{2,40}:\s*", "", topic), 16)
        return json.dumps({
            "title": _cap(t),
            "thesis": f"{_cap(t)} is best understood by weighing the strongest available evidence against its limits.",
            "angle": "Evidence-first overview that separates what is known from what is assumed.",
            "key_questions": [f"What is {t}?", f"What does research say about {t}?",
                              f"What are the main debates or limitations around {t}?", "What should readers take away?"],
            "scope_limits": "Focus on peer-reviewed evidence; avoid speculation."})

    if p == "research:plan":
        k = _kw(topic)
        return json.dumps({"sub_questions": (ctx.get("brief") or {}).get("key_questions", [])[:4],
                           "queries": [k, f"{k} review", f"{k} evidence", f"{k} effects", f"{k} limitations"]})

    if p == "research:gaps":
        k = _kw(topic)
        if ctx.get("round", 0) == 0:
            return json.dumps({"covered": ["background"], "gaps": ["counter-evidence"], "queries": [f"{k} meta-analysis", f"{k} criticism"]})
        return json.dumps({"covered": ["background", "evidence"], "gaps": [], "queries": []})

    if p == "research:notes":
        lg = ctx.get("ledger")
        notes = []
        for sid in ctx.get("sids", []):
            s = lg.get(sid) if lg else None
            if not s or not s.passages:
                continue
            q = _first_sentence(s.passages[0].text)
            q = " ".join(q.split()[:35])
            notes.append({"sid": sid, "pid": s.passages[0].pid, "finding": q, "quote": q})
        return json.dumps({"notes": notes})

    if p == "outline":
        lg = ctx.get("ledger")
        ids = lg.ids() if lg else []
        n = int(ctx.get("n_sections", 5))
        brief = ctx.get("brief") or {}
        qs = [re.sub(r"\?$", "", q) for q in brief.get("key_questions", [])]
        pool = ["The evidence base", "Debates and limitations", "Who is affected, and how", "Implications",
                "Open questions"]
        heads = ["Introduction"] + pool[: max(0, n - 2)] + ["Conclusion"]
        del qs
        secs = []
        for i, h in enumerate(heads):
            ev = [ids[(i * 2 + j) % len(ids)] for j in range(2)] if ids and 0 < i < len(heads) - 1 else ([ids[0]] if ids and i == 0 else [])
            secs.append({"heading": h, "purpose": f"Develop: {h.lower()}", "words": 150,
                         "points": [{"text": f"Key point about {h.lower()}", "evidence": sorted(set(ev))}]})
        return json.dumps({"title": brief.get("title", _cap(_short_topic(topic))), "thesis": brief.get("thesis", ""), "sections": secs})

    if p == "draft":
        lg = ctx.get("ledger")
        sec = ctx.get("section", {})
        i, n = ctx.get("index", 0), ctx.get("n", 1)
        h = sec.get("heading", "Section")
        ids = [x for x in ctx.get("ids", []) if lg and lg.get(x)][:3]
        out = [f"## {h}", ""]
        t = _short_topic(topic, 16)
        is_q = bool(re.match(r"(?i)(should|do|does|did|is|are|can|could|will|would|how|why|what|when|which|who)\b", t))
        subject = f"the question \u201c{t}?\u201d" if is_q else t.lower()
        ref = "this question" if is_q else t.lower()
        if i == 0:
            out.append(f"Debates about {subject} often move faster than the facts behind them. This piece separates what is "
                       f"established from what is merely assumed.")
            out.append(PLANTED_UNCITED)
        elif i == n - 1:
            out.append(f"Taken together, the sources reviewed here point to a picture that is more nuanced than popular accounts of {ref} suggest.")
        else:
            out.append(f"This part of the argument turns to {h.lower()}.")
        for k, sid in enumerate(ids):
            s = lg.get(sid)
            raw = s.passages[0].text if s.passages else s.text
            raw = re.sub(r"^\s*(abstract|background|introduction|objectives?|purpose|aims?|context|methods?)(\s*[:.\-]\s*|\s+(?=[A-Z]))", "", raw, flags=re.I)
            fact = " ".join(_first_sentence(raw).rstrip(". ").split()[:40])
            who = s.short_cite().split(",")[0]
            plural = "&" in who or "et al" in who
            lead = [f"As {who} {'note' if plural else 'notes'},", f"{who} {'observe' if plural else 'observes'} that",
                    f"In the words of {who},"][k % 3]
            out.append(f"{lead} \u201c{fact[0].lower() + fact[1:] if fact.split()[0].lower() in STOPWORDS else fact}\u201d [{sid}].")
        if i == 1 and ids:
            out.append(f"{PLANTED_STAT} [{ids[0]}].")
        if i == n - 1:
            out.append("The strongest conclusions are the ones that rest on several independent sources, and those are the ones worth acting on.")
        else:
            out.append("These findings matter because they shape how the rest of the argument should be weighed.")
        return out[0] + "\n\n" + " ".join(out[2:])

    if p == "verify:claims":
        return json.dumps({"results": []})  # demo defers to the deterministic lexical verifier

    if p == "repair":
        fixes = []
        for c in ctx.get("flagged", []):
            st = c.get("status")
            sent = c.get("sentence", "")
            if st == "needs_citation" and sent.strip() != PLANTED_UNCITED:
                fixes.append({"id": c["cid"], "action": "delete", "text": ""})
            elif st == "needs_citation":
                fixes.append({"id": c["cid"], "action": "opinion",
                              "text": "Interest in this topic appears to have grown in recent years, though precise figures vary."})
            elif st in ("fabricated_citation", "unsupported", "contradicted") or c.get("numbers_missing"):
                fixes.append({"id": c["cid"], "action": "delete", "text": ""})
            elif st == "partial":
                fixes.append({"id": c["cid"], "action": "hedge",
                              "text": re.sub(r"\b(shows|proves|demonstrates)\b", "suggests", sent)})
        return json.dumps({"fixes": fixes})

    if p == "critique":
        from verity.coach.stylometry import metrics, target_fit
        m = get_mode(ctx.get("mode", "general"))
        met = metrics(ctx.get("draft", ""))
        fit = target_fit(met, m["targets"])
        avg = sum(f["fit"] for f in fit.values()) / max(1, len(fit))
        crit = [{"name": r, "score": max(4, min(9, round(5 + 4 * avg) - (i % 2))), "comment": "Assessed by the offline demo heuristics."}
                for i, r in enumerate(m["rubric"])]
        fixes = [{"section": "global", "fix": f"Bring '{METRIC_INFO.get(k, (k.replace('_', ' '),))[0].lower()}' toward {v['lo']}–{v['hi']} (now {v['value']})."}
                 for k, v in fit.items() if v["status"] != "on_target"][:3]
        return json.dumps({"criteria": crit, "overall": round(sum(c["score"] for c in crit) / len(crit)),
                           "strengths": ["Claims are tied to retrieved sources.", "Clear section structure."], "top_fixes": fixes})

    if p == "polish":
        return ctx.get("section_text", "")

    if p == "coach:analyze":
        return json.dumps(_demo_coach(ctx))

    if p == "coach:profile":
        met = ctx.get("metrics", {})
        rhythm = "short, punchy sentences" if met.get("avg_sentence_len", 18) < 15 else \
            "long, layered sentences" if met.get("avg_sentence_len", 18) > 24 else "medium-length, balanced sentences"
        return json.dumps({
            "voice_summary": f"A {'conversational' if met.get('flesch', 50) > 60 else 'considered, formal'} voice with {rhythm}.",
            "signature_moves": ["Uses " + ("first person" if met.get("first_person_pct", 0) > 1 else "an impersonal stance"),
                                "Paragraphs of about %s sentences" % met.get("avg_paragraph_sents", "?")],
            "rhythm": rhythm, "vocabulary": "Vocabulary range score %s" % met.get("lexical_diversity", "?"),
            "do": ["Keep sentence lengths near %s words" % met.get("avg_sentence_len", "?")], "dont": ["Use clichés"]})

    if p == "coach:practice":
        pr = ctx.get("priorities") or ["clarity"]
        return json.dumps({"title": "Ten-minute tighten", "prompt": f"Rewrite your opening paragraph focusing on: {pr[0]}",
                           "constraints": ["Max 120 words", "No sentence over 25 words", "No filler words"],
                           "focus": pr[0], "minutes": 10})

    if p == "coach:chat":
        an = (ctx.get("analysis") or {})
        met = an.get("metrics", {})
        q = (ctx.get("history") or [{}])[-1].get("content", "")
        return (f"Good question. (Demo coach: connect a real model in **Models** for a full conversation.)\n\n"
                f"You asked: *{q[:160]}*\n\nFrom the measurable side: your average sentence is **{met.get('avg_sentence_len', '?')} words**, "
                f"reading ease is **{met.get('flesch', '?')}**, and **{met.get('passive_pct', '?')}%** of sentences look passive. "
                "Pick the single highlighted issue that appears most often in your text and fix every instance of it first; "
                "one pattern fixed everywhere beats ten fixed once.")

    return "{}"


def _lint_suggestion(msg: str) -> str:
    m = msg.lower()
    for keys, tip in ((("passive",), "Name who acts: put the doer first and give them an active verb."),
                      (("filler", "hedge", "intensifier", "very", "basically"), "Delete it and reread: the sentence usually stands without it."),
                      (("clich", "stock phrase"), "Replace it with the concrete point you actually mean."),
                      (("nominal",), "Turn the noun back into a verb (make a decision → decide)."),
                      (("long", "words"), "Split it where the idea turns, and lead with the main clause."),
                      (("wordy", "throat", "important to note"), "Cut the warm-up and start with the claim itself.")):
        if any(k in m for k in keys):
            return tip
    return "Say it more directly, with a concrete noun and an active verb."


def _demo_coach(ctx: Dict[str, Any]) -> Dict[str, Any]:
    text = ctx.get("text", "")
    met = ctx.get("metrics", {})
    fit = ctx.get("fit", {})
    m = get_mode(ctx.get("mode", "general"))
    sents = split_sentences(text)
    lint_spans = [(it["start"], it["end"]) for it in (ctx.get("lint") or [])]

    def clean(sent: str) -> bool:
        i = text.find(sent)
        return i >= 0 and all(e <= i or st_ >= i + len(sent) for st_, e in lint_spans)
    good = [s for s in sents if 10 <= len(s.split()) <= 24 and clean(s)][:3]
    strengths = [{"quote": s, "why": "Clear, well-proportioned sentence that carries one idea."} for s in good]
    issues = []
    for it in (ctx.get("lint") or [])[:6]:
        quote = text[it["start"]:it["end"]]
        issues.append({"quote": quote, "type": it["type"], "severity": it["severity"],
                       "explanation": it["message"], "suggestion": _lint_suggestion(it["message"])})
    if sents:
        longest = max(sents, key=lambda s: len(s.split()))
        if len(longest.split()) > 28 and not any(i["quote"] == longest for i in issues):
            issues.append({"quote": longest, "type": "clarity", "severity": "high",
                           "explanation": f"At {len(longest.split())} words this sentence asks a lot of the reader.",
                           "suggestion": "Split it where the idea turns, and lead with the main clause."})
    rubric = []  # judging argument, evidence or citation quality needs a real model: the demo coach does not pretend to
    misses = [k for k, v in fit.items() if v["status"] != "on_target"]
    priorities = [f"Bring {METRIC_INFO.get(k, (k.replace('_', ' '),))[0].lower()} into the {m['label']} range ({fit[k]['lo']}–{fit[k]['hi']}; you are at {fit[k]['value']})"
                  for k in misses[:3]] or ["Keep doing what you're doing: your metrics are on target."]
    demo = {}
    if sents:
        longest = max(sents, key=lambda s: len(s.split()))
        parts = re.split(r",\s+(?:and|but|which|while)\s+", longest, maxsplit=1)
        rew = (parts[0].rstrip(".") + ". " + _cap(parts[1])) if len(parts) == 2 else longest
        demo = {"original": longest, "rewrite": rew, "what_changed": "Split at the turn in the idea so each sentence does one job."}
    return {"summary": f"Your writing averages {met.get('avg_sentence_len')} words per sentence with reading ease {met.get('flesch')}. "
                       f"{len(misses)} of {len(fit)} style targets for {m['label']} writing are off-range. (Demo coach: style is measured; "
                       f"argument and evidence quality need a real model, so no rubric scores are given.)",
            "voice_description": "Measured from metrics only in demo mode.",
            "strengths": strengths, "issues": issues, "rubric": rubric, "priorities": priorities,
            "exercises": [{"title": "One-idea sentences", "instructions": "Take your longest paragraph and give every sentence exactly one idea.", "minutes": 10},
                          {"title": "Verb hunt", "instructions": "Circle every 'is/was/were + -ed'. Rewrite half with an active subject.", "minutes": 8}],
            "demo_rewrite": demo}
