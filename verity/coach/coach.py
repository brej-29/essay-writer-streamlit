"""Writing coach: combines deterministic metrics/linting with model feedback anchored to exact quotes."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterator, List, Optional

from verity import prompts
from verity.coach.stylometry import lint, metrics, target_fit
from verity.jsonutil import conform
from verity.llm import LLM
from verity.styles import mode as get_mode
from verity.textutil import fuzzy_find


def analyze(text: str, goal: str, mode_key: str, llm: LLM, focus: List[str],
            aspiration_text: str = "") -> Dict[str, Any]:
    m = get_mode(mode_key)
    met = metrics(text)
    fit = target_fit(met, m["targets"])
    asp_metrics = metrics(aspiration_text) if aspiration_text.strip() else None
    asp = ""
    if aspiration_text.strip():
        asp = (f"The writer wants to sound more like this example (metrics: {json.dumps(asp_metrics)}):\n"
               f"\"\"\"{aspiration_text[:3000]}\"\"\"")
    fb = llm.complete_json(
        prompts.COACH_SYSTEM.format(mode_label=m["label"], voice=m["voice"]),
        prompts.COACH_ANALYZE.format(goal=goal or "(not stated)", focus=", ".join(focus) or "all",
                                     metrics=json.dumps(met), targets=json.dumps(m["targets"]), aspiration=asp,
                                     text=text[:16000], rubric=", ".join(m["rubric"])),
        purpose="coach:analyze", temperature=0.3,
        shape={"summary": str, "voice_description": str, "strengths": [dict], "issues": [dict], "rubric": [dict],
               "priorities": [str], "exercises": [dict]},
        ctx={"text": text, "metrics": met, "fit": fit, "mode": mode_key, "goal": goal, "lint": lint(text)})
    # anchor model quotes to exact spans; drop anything that is not really in the text
    anchored: List[Dict[str, Any]] = []
    dropped = 0
    for kind in ("strengths", "issues"):
        keep = []
        for it in fb.get(kind, []):
            it = conform(it, {k: str for k in ("quote", "why", "type", "severity", "explanation", "suggestion")})
            s, e, r = fuzzy_find(str(it.get("quote", "")), text)
            if r >= 0.8:
                it.update({"start": s, "end": e, "anchored": True})
                keep.append(it)
                anchored.append({"start": s, "end": e, "type": "strength" if kind == "strengths" else it.get("type", "style"),
                                 "message": it.get("why") if kind == "strengths" else
                                 f"{it.get('explanation', '')} → {it.get('suggestion', '')}",
                                 "severity": "good" if kind == "strengths" else it.get("severity", "medium"), "source": "coach"})
            else:
                dropped += 1
        if kind == "issues":  # the same span flagged twice (linter + long-sentence rule) is one issue
            seen, uniq = set(), []
            for it in keep:
                if (it["start"], it["end"]) not in seen:
                    seen.add((it["start"], it["end"]))
                    uniq.append(it)
            keep = uniq
        fb[kind] = keep
    fb["exercises"] = [conform(x, {"title": str, "instructions": str, "minutes": str}) for x in fb.get("exercises", [])]
    fb["demo_rewrite"] = conform(fb.get("demo_rewrite"), {"original": str, "rewrite": str, "what_changed": str})
    rubric = fb.get("rubric", [])
    for r in rubric:  # "8/10", "8" and 8 all mean 8; anything else counts as 0
        m_score = re.match(r"\s*(\d+(?:\.\d+)?)", str(r.get("score")))
        r["name"] = str(r.get("name") or "Criterion")
        r["score"] = min(10.0, float(m_score.group(1))) if m_score else 0
    overall = round(sum(r["score"] for r in rubric) / len(rubric), 1) if rubric else None
    overall_kind = "overall / 10"
    if overall is None and fit:  # no rubric judgement (e.g. demo coach): report measured style fit, labelled as such
        overall = round(10 * sum(f["fit"] for f in fit.values()) / len(fit), 1)
        overall_kind = "style fit / 10"
    return {"metrics": met, "fit": fit, "aspiration_metrics": asp_metrics, "feedback": fb,
            "annotations": merge_annotations(anchored, lint(text)), "overall": overall, "overall_kind": overall_kind, "dropped_quotes": dropped,
            "mode": mode_key, "goal": goal}


def merge_annotations(primary: List[Dict[str, Any]], secondary: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Coach annotations win over linter ones when they overlap."""
    out = sorted(primary, key=lambda a: a["start"])
    taken = [(a["start"], a["end"]) for a in out]
    for a in secondary:
        if all(a["end"] <= s or a["start"] >= e for s, e in taken):
            out.append(a)
            taken.append((a["start"], a["end"]))
    out.sort(key=lambda a: a["start"])
    final, last = [], -1
    for a in out:
        if a["start"] >= last:
            final.append(a)
            last = a["end"]
    return final


def style_profile(samples: List[str], llm: LLM) -> Dict[str, Any]:
    text = "\n\n---\n\n".join(samples)
    met = metrics(text)
    vp = llm.complete_json("You are a stylistics expert.",
                           prompts.STYLE_PROFILE.format(metrics=json.dumps(met), text=text[:14000]),
                           purpose="coach:profile", ctx={"text": text, "metrics": met},
                           shape={"voice_summary": str, "rhythm": str, "signature_moves": [str], "do": [str], "dont": [str]})
    vp["metrics"] = met
    return vp


def practice(mode_key: str, goal: str, priorities: List[str], llm: LLM) -> Dict[str, Any]:
    m = get_mode(mode_key)
    return llm.complete_json("You design writing exercises.",
                             prompts.PRACTICE.format(mode_label=m["label"], goal=goal or "write better",
                                                     priorities="; ".join(priorities) or "general clarity"),
                             purpose="coach:practice", temperature=0.8,
                             shape={"title": str, "prompt": str, "constraints": [str], "focus": str},
                             ctx={"mode": mode_key, "goal": goal, "priorities": priorities})


def chat(history: List[Dict[str, str]], text: str, analysis: Optional[Dict[str, Any]], mode_key: str,
         llm: LLM) -> Iterator[str]:
    m = get_mode(mode_key)
    system = prompts.COACH_SYSTEM.format(mode_label=m["label"], voice=m["voice"]) + (
        "\nAnswer the writer's questions about THEIR text. Teach; don't ghost-write more than a sentence or two as an example."
        f"\n\nTheir text:\n\"\"\"{text[:8000]}\"\"\"\n\nYour earlier analysis: {json.dumps((analysis or {}).get('feedback', {}))[:4000]}")
    convo = "\n".join(f"{h['role'].upper()}: {h['content']}" for h in history[-10:])
    yield from llm.stream(system, convo + "\nCOACH:", purpose="coach:chat",
                          ctx={"history": history, "text": text, "analysis": analysis, "mode": mode_key})
