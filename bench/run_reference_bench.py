"""Benchmark: can the citation checker tell real references from fabricated ones?

Ground truth: bench/references.jsonl (21 real incl. 1 retracted, 17 fabricated in 4 styles of fabrication).
Positive class = "problem" (fabricated or retracted). A real, non-retracted reference should be "verified".
Runs live against Crossref + OpenAlex. Writes bench/results_references.json.

    python -m bench.run_reference_bench
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from verity.verify.references import check_references, parse_reference  # noqa: E402


def main(dataset: str = "references", out_dir: "Path | None" = None) -> dict:
    items = [json.loads(l) for l in (ROOT / "bench" / f"{dataset}.jsonl").read_text().splitlines() if l.strip()]
    t0 = time.time()
    checks = check_references([parse_reference(i["raw"]) for i in items], workers=3)
    rows = []
    tp = fp = tn = fn = 0
    errors = 0
    by_cat: dict = {}
    for it, ch in zip(items, checks):
        if ch.status == "error":
            errors += 1
        problem_truth = it["truth"] in ("fake", "retracted")
        flagged = ch.status != "verified"
        exact = (it["truth"] == "retracted" and ch.status == "retracted") or (it["truth"] == "real" and ch.status == "verified") \
            or (it["truth"] == "fake" and ch.status in ("not_found", "doi_mismatch", "mismatch"))
        if problem_truth and flagged:
            tp += 1
        elif problem_truth and not flagged:
            fn += 1
        elif not problem_truth and flagged:
            fp += 1
        else:
            tn += 1
        c = by_cat.setdefault(it["category"], {"n": 0, "correct": 0, "statuses": Counter()})
        c["n"] += 1
        c["correct"] += int(exact)
        c["statuses"][ch.status] += 1
        rows.append({"id": it["id"], "truth": it["truth"], "category": it["category"], "status": ch.status,
                     "confidence": ch.confidence, "correct": exact, "notes": ch.notes,
                     "match_title": (ch.match or {}).get("title")})
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = {
        "benchmark": "reference-existence", "dataset": dataset, "date": time.strftime("%Y-%m-%d %H:%M"), "n": len(items),
        "seconds": round(time.time() - t0, 1), "registry_errors": errors,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
        "accuracy": round((tp + tn) / len(items), 3),
        "exact_status_accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
        "by_category": {k: {"n": v["n"], "correct": v["correct"], "statuses": dict(v["statuses"])} for k, v in by_cat.items()},
        "rows": rows,
    }
    d = out_dir or (ROOT / "bench")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"results_{dataset}.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    r = main(sys.argv[1] if len(sys.argv) > 1 else "references")
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=2))
    for row in r["rows"]:
        if not row["correct"]:
            print("MISS", row["id"], row["truth"], row["status"], row["notes"], row["match_title"])
