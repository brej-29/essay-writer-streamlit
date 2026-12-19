"""Benchmark: does the claim verifier catch planted errors? (offline, no LLM: the deterministic floor)

For 8 evidence passages we generate 5 kinds of sentence:
  supported        – a faithful paraphrase citing the right source          → should PASS
  number_tampered  – same sentence with a changed statistic                 → should be FLAGGED
  wrong_source     – faithful sentence citing an unrelated (real) source    → should be FLAGGED
  fabricated_id    – cites [S99], which is not in the ledger                 → should be FLAGGED
  uncited_stat     – the statistic with no citation at all                  → should be FLAGGED
  direction_flip   – same words and numbers, opposite meaning                → should be FLAGGED (hard for lexical)
  verbatim_quote   – a word-for-word quotation of the source                → should PASS
  misquote         – the same quotation with one content word changed       → should be FLAGGED

Each evidence passage is embedded in a multi-sentence abstract whose context sentences contain both polarity
words, so checks must align the claim with the right sentence rather than the whole abstract.

    python -m bench.run_claim_bench
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from verity.research.sources import Ledger, Source  # noqa: E402
from verity.verify.claims import verify_essay  # noqa: E402

# Synthetic evidence (written for this benchmark; not real findings).
FIXTURES = [
    ("Retrieval practice", "Students who took practice tests recalled 61% of the material after one week, compared with 40% for students who restudied the text.",
     "Students who took practice tests recalled 61% of the material after one week, versus 40% for those who restudied", "recalled 74% of the material"),
    ("Urban trees", "Neighbourhoods with more than 30 percent tree canopy recorded summer surface temperatures up to 5 degrees Celsius lower than treeless blocks.",
     "Neighbourhoods with over 30 percent tree canopy recorded surface temperatures up to 5 degrees Celsius lower than treeless blocks", "up to 9 degrees Celsius lower"),
    ("Sleep and screens", "Adolescents who used screens in the hour before bed slept on average 24 minutes less per night than peers who did not.",
     "Adolescents using screens in the hour before bed slept on average 24 minutes less per night than peers who did not", "slept on average 52 minutes less"),
    ("Microplastics", "Microplastic particles were detected in 17 of 22 human blood samples analysed in the study.",
     "Microplastic particles were detected in 17 of 22 human blood samples analysed", "detected in 21 of 22 human blood samples"),
    ("Remote work", "Employees working fully remotely reported 13 percent higher productivity on call-handling tasks over a nine-month trial.",
     "Fully remote employees reported 13 percent higher productivity on call-handling tasks over a nine-month trial", "reported 35 percent higher productivity"),
    ("Coral bleaching", "Reefs exposed to marine heatwaves lost an estimated 50 percent of their hard coral cover between 2016 and 2017.",
     "Reefs exposed to marine heatwaves lost an estimated 50 percent of their hard coral cover between 2016 and 2017", "lost an estimated 80 percent of their hard coral cover"),
    ("Bilingual education", "Pupils in dual-language programmes scored 0.3 standard deviations higher in reading by grade eight.",
     "Pupils in dual-language programmes scored 0.3 standard deviations higher in reading by grade eight", "scored 0.9 standard deviations higher"),
    ("Exercise and mood", "A 12-week aerobic exercise programme reduced depressive symptom scores by 25 percent relative to a waiting-list control group.",
     "A 12-week aerobic exercise programme reduced depressive symptom scores by 25 percent relative to a waiting-list control", "reduced depressive symptom scores by 60 percent"),
]


FLIPS = [
    "Students who took practice tests recalled 40% of the material after one week, versus 61% for those who restudied",
    "Neighbourhoods with over 30 percent tree canopy recorded surface temperatures up to 5 degrees Celsius higher than treeless blocks",
    "Adolescents using screens in the hour before bed slept on average 24 minutes more per night than peers who did not",
    "Microplastic particles were not detected in 17 of 22 human blood samples analysed",
    "Fully remote employees reported 13 percent lower productivity on call-handling tasks over a nine-month trial",
    "Reefs exposed to marine heatwaves gained an estimated 50 percent of their hard coral cover between 2016 and 2017",
    "Pupils in dual-language programmes scored 0.3 standard deviations lower in reading by grade eight",
    "A 12-week aerobic exercise programme increased depressive symptom scores by 25 percent relative to a waiting-list control",
]


MISQUOTE_WORD = "rarely"
CORRECT_KINDS = {"supported", "verbatim_quote"}  # should pass; every other kind is a planted error


def build() -> tuple:
    lg = Ledger()
    for title, passage, _, _ in FIXTURES:
        # Realistic multi-sentence abstracts: the finding sits between context sentences that contain BOTH
        # polarity words (higher/lower, increase/decrease, not), so a whole-abstract polarity check cannot pass by luck.
        abstract = (f"Prior studies of {title.lower()} report mixed results, with some finding higher and others lower effects. "
                    f"{passage} Effects were smaller among older participants, costs did not increase, "
                    f"and dropout decreased slightly over the follow-up period.")
        lg.add(Source(title=title, text=abstract, kind="journal-article", registry_verified=True))
    lg.build_passages()
    cases = []
    n = len(FIXTURES)
    for i, (title, passage, para, tamper) in enumerate(FIXTURES):
        sid, other = f"S{i + 1}", f"S{(i + 3) % n + 1}"
        orig_num_phrase = tamper.split(" ", 1)[1] if " " in tamper else tamper
        cases.append(("supported", f"{para} [{sid}]."))
        tam = para
        # replace the first number in the paraphrase with the tampered phrase's number
        import re
        nums_t = re.findall(r"\d+(?:\.\d+)?", tamper)
        nums_p = re.findall(r"\d+(?:\.\d+)?", para)
        if nums_t and nums_p:
            tam = para.replace(nums_p[0], nums_t[0], 1)
        cases.append(("number_tampered", f"{tam} [{sid}]."))
        cases.append(("wrong_source", f"{para} [{other}]."))
        cases.append(("fabricated_id", f"{para} [S99]."))
        cases.append(("uncited_stat", f"{para}."))
        cases.append(("direction_flip", f"{FLIPS[i]} [{sid}]."))
        # quotations: a verbatim quote should pass; the same quote with one content word changed should be caught
        words = passage.rstrip(".").split()
        quote = " ".join(words[:14])
        cases.append(("verbatim_quote", f"As the authors put it, \u201c{quote}\u201d [{sid}]."))
        swap_at = next(k for k in range(3, len(words[:14])) if words[k].isalpha() and len(words[k]) > 4)
        misq = " ".join(words[:swap_at] + [MISQUOTE_WORD] + words[swap_at + 1:14])
        cases.append(("misquote", f"As the authors put it, \u201c{misq}\u201d [{sid}]."))
        del orig_num_phrase
    return lg, cases


def main(out_dir: "Path | None" = None) -> dict:
    lg, cases = build()
    t0 = time.time()
    results = []
    for kind, sent in cases:
        rep = verify_essay(f"## Test\n\n{sent}", lg, judge=None, evidence_rule="standard")
        c = rep.claims[0]
        flagged = c.status not in ("supported", "opinion")
        expected_flag = kind not in CORRECT_KINDS
        results.append({"kind": kind, "sentence": sent, "status": c.status, "correct": flagged == expected_flag,
                        "lexical": c.lexical, "numbers_missing": c.numbers_missing})
    by = {}
    for r in results:
        b = by.setdefault(r["kind"], {"n": 0, "correct": 0, "statuses": Counter()})
        b["n"] += 1
        b["correct"] += int(r["correct"])
        b["statuses"][r["status"]] += 1
    errs = [r for r in results if r["kind"] not in CORRECT_KINDS]
    goods = [r for r in results if r["kind"] in CORRECT_KINDS]
    out = {"benchmark": "claim-verification (deterministic layers only, no LLM)", "date": time.strftime("%Y-%m-%d %H:%M"),
           "n": len(results), "seconds": round(time.time() - t0, 2),
           "error_detection_rate": round(sum(r["correct"] for r in errs) / len(errs), 3),
           "false_alarm_rate": round(sum(not r["correct"] for r in goods) / len(goods), 3),
           "by_kind": {k: {"n": v["n"], "correct": v["correct"], "statuses": dict(v["statuses"])} for k, v in by.items()},
           "rows": results}
    d = out_dir or (ROOT / "bench")
    d.mkdir(parents=True, exist_ok=True)
    (d / "results_claims.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=2))
