"""End-to-end benchmark: run the whole pipeline with ANY model and measure how faithfully it writes.

For each topic (spread across the four writing modes) it records, for the first draft and the final text:
trust score, fabricated citations, unsupported / contradicted claims, uncited facts; plus sources found and
cited, words, LLM calls, tokens and wall time. Results go to bench/results_e2e_<label>.json and appear as a
leaderboard on the in-app "Why Verity" page.

Examples:
    python bench/run_e2e_bench.py --provider demo                       # offline smoke test (no LLM)
    python bench/run_e2e_bench.py --provider ollama --model llama3.1:8b
    python bench/run_e2e_bench.py --provider lmstudio --model qwen2.5-7b-instruct
    python bench/run_e2e_bench.py --provider openai --model gpt-4o-mini  # key from OPENAI_API_KEY
    python bench/run_e2e_bench.py --provider custom --base-url http://localhost:8000/v1 --model my-model --api-key-env MY_KEY
    python bench/run_e2e_bench.py --provider ollama --model llama3.1:8b --verifier-provider openai --verifier-model gpt-4o-mini

Add --research off to measure writing without live search (faster, no network), --limit N for fewer topics.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from verity.llm import ModelRouter, ProviderConfig  # noqa: E402
from verity.pipeline import BAD, Pipeline, WriteConfig  # noqa: E402

TOPICS = [
    ("Should schools ban smartphones during the school day?", "student"),
    ("Does homework improve academic achievement in primary school?", "student"),
    ("What does the evidence say about retrieval practice for long-term learning?", "academic"),
    ("How effective are carbon taxes at reducing emissions?", "academic"),
    ("Is intermittent fasting better for weight loss than calorie restriction?", "blog"),
    ("Does working from home hurt productivity?", "blog"),
    ("How do microplastics affect human health?", "general"),
    ("Does green space improve mental health in cities?", "general"),
]


def _counts(v: dict) -> dict:
    c = v.get("counts", {})
    graded = sum(n for k, n in c.items() if k != "opinion")
    return {"score": v.get("score"), "grade": v.get("grade"), "claims": graded,
            "supported": c.get("supported", 0), "partial": c.get("partial", 0),
            **{k: c.get(k, 0) for k in BAD}}


def run(args) -> dict:
    writer = ProviderConfig(provider=args.provider, model=args.model or "", base_url=args.base_url,
                            temperature=args.temperature, max_tokens=args.max_tokens, timeout=args.timeout)
    if args.api_key_env:
        writer.api_key = os.environ.get(args.api_key_env)
    if args.provider == "demo":
        writer.model = writer.model or "verity-demo"
    configs = {"writer": writer}
    if args.verifier_provider:
        configs["verifier"] = ProviderConfig(provider=args.verifier_provider, model=args.verifier_model or "",
                                             base_url=args.verifier_base_url, temperature=0.0, timeout=args.timeout)
    label = args.label or re.sub(r"[^a-zA-Z0-9._-]+", "-", f"{args.provider}-{writer.model}").strip("-")
    rows = []
    for topic, mode in TOPICS[: args.limit or None]:
        t0 = time.time()
        router = ModelRouter(configs=dict(configs))
        cfg = WriteConfig(topic=topic, mode=mode, words=args.words, research_depth=args.research, repair_rounds=args.repairs)
        errors: list = []
        res = Pipeline(cfg, router, on_event=lambda e: errors.append(e["message"]) if e["type"] == "error" else None).run_sync()
        row = {"topic": topic, "mode": mode, "seconds": round(time.time() - t0, 1)}
        if not res:
            row["error"] = (errors or ["run failed"])[-1][:300]
            print(f"  ✗ {topic[:60]}: {row['error']}", flush=True)
            rows.append(row)
            continue
        hist = res.get("verification_history") or []
        first = _counts(hist[0]) if hist else _counts(res["verification"])
        final = _counts(res["verification"])
        calls = res.get("calls", [])
        row.update({"first": first, "final": final, "sources": len(res.get("sources", [])),
                    "search_errors": (res.get("research", {}).get("stats") or {}).get("errors", 0),
                    "cited": len(res.get("cited_order", [])), "words": res.get("words"), "repairs": len(res.get("fixes", [])),
                    "history": [{"stage": h["stage"], **_counts(h)} for h in hist],
                    # what the endpoint says answered: routers such as OmniRoute or OpenRouter can substitute a model
                    "served_models": dict(Counter(c["served_model"] for c in calls if c.get("served_model"))),
                    "llm_calls": len(calls), "failed_calls": sum(1 for c in calls if not c.get("ok", True)),
                    "input_tokens": sum(c.get("input_tokens") or 0 for c in calls),
                    "output_tokens": sum(c.get("output_tokens") or 0 for c in calls)})
        print(f"  ✓ {topic[:60]:60} first {first['score']:>5} ({first['grade']}) → final {final['score']:>5} ({final['grade']})"
              f" · fabricated {first['fabricated_citation']}→{final['fabricated_citation']} · {row['seconds']}s", flush=True)
        rows.append(row)

    ok = [r for r in rows if "first" in r]

    def avg(path):
        vals = [r[path[0]][path[1]] for r in ok if r[path[0]].get("grade") != "N/A"]
        return round(sum(vals) / len(vals), 1) if vals else None

    def total(path):
        return sum(r[path[0]][path[1]] for r in ok)

    claims_first = total(("first", "claims")) or 1
    served = sum((Counter(r["served_models"]) for r in ok), Counter())
    summary = {
        "served_models": dict(served.most_common()),
        "failed_calls": sum(r["failed_calls"] for r in ok),
        "runs_ok": len(ok), "runs": len(rows),
        "first_draft_trust": avg(("first", "score")), "final_trust": avg(("final", "score")),
        "fabricated_citations_first": total(("first", "fabricated_citation")),
        "fabricated_citations_final": total(("final", "fabricated_citation")),
        "bad_claim_rate_first": round(sum(total(("first", k)) for k in BAD) / claims_first, 3),
        "bad_claim_rate_final": round(sum(total(("final", k)) for k in BAD) / (total(("final", "claims")) or 1), 3),
        "avg_seconds": round(sum(r["seconds"] for r in ok) / len(ok), 1) if ok else None,
        "avg_words": round(sum(r["words"] or 0 for r in ok) / len(ok)) if ok else None,
    }
    out = {"benchmark": "end-to-end writing faithfulness", "label": label, "date": time.strftime("%Y-%m-%d %H:%M"),
           "writer": writer.label(), "verifier": configs.get("verifier", writer).label(),
           "research": args.research, "words": args.words, "summary": summary, "rows": rows,
           "note": "Demo provider is an extractive stand-in that plants two errors per essay." if args.provider == "demo" else ""}
    d = Path(args.out_dir) if args.out_dir else ROOT / "bench"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"results_e2e_{label}.json").write_text(json.dumps(out, indent=2))
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", default="demo", help="demo, ollama, lmstudio, openai, anthropic, gemini, openrouter, groq, custom, ...")
    ap.add_argument("--model", default="")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-env", default=None, help="name of an environment variable holding the key to send to --base-url")
    ap.add_argument("--verifier-provider", default=None, help="optional separate judge model")
    ap.add_argument("--verifier-model", default=None)
    ap.add_argument("--verifier-base-url", default=None)
    ap.add_argument("--research", default="quick", choices=["off", "quick", "deep"])
    ap.add_argument("--words", type=int, default=700)
    ap.add_argument("--repairs", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--limit", type=int, default=0, help="only the first N topics")
    ap.add_argument("--label", default="", help="name for the results file (default: provider-model)")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    print(f"Verity end-to-end benchmark · writer {args.provider}:{args.model or '(default)'} · research {args.research}", flush=True)
    out = run(args)
    print(json.dumps(out["summary"], indent=2))
    return out


if __name__ == "__main__":
    main()
