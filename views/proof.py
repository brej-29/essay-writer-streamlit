import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from verity.store import home
from verity.ui import components as C
from verity.verify.claims import STATUS_META, verify_essay

E = html.escape
ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"


LIVE = home() / "bench"  # in-app re-runs go here, never over the committed results


def load(name: str):
    """Prefer an in-app live re-run, else the committed result. Adds `_live` so the page can say which it is."""
    for d, live in ((LIVE, True), (BENCH, False)):
        try:
            data = json.loads((d / name).read_text())
            data["_live"] = live
            return data
        except Exception:
            continue
    return None


st.html(C.hero("Why Verity", 'Don\'t trust us. <span class="v-grad">Check.</span>',
               "Most AI writing tools generate. Verity generates and then proves each claim, or shows you exactly where it can't. "
               "Every number on this page comes from a benchmark in this repo that you can re-run yourself.",
               [("Reproducible benchmarks", "green"), ("Held-out test set", "cyan"), ("Limitations stated", "amber")]))

# ----------------------------------------------------------------------------- problem
st.html('<div class="v-section-title">The problem is real</div>')
st.html('<div class="v-grid">' + "".join([
    C.feature_card("👻", "146,932+", 'hallucinated citations estimated in scholarly papers from 2025 alone, from an audit of 111M references. '
                   '<a href="https://arxiv.org/abs/2605.07723" target="_blank">arXiv:2605.07723</a>'),
    C.feature_card("📉", "≤ 47.5%", 'citation existence rate: no model tested across four models and five prompting regimes beat it. '
                   '<a href="https://arxiv.org/abs/2603.07287" target="_blank">arXiv:2603.07287</a>'),
    C.feature_card("🚨", "61%", 'of non-native English speakers\' human-written essays were wrongly flagged as AI by detectors (avg. of 7 tools). '
                   '<a href="https://www.hepi.ac.uk/2026/08/27/ai-detectors-and-the-fairness-gap-read-the-evidence-before-you-trust-the-score/" target="_blank">HEPI, 2026</a>'),
    C.feature_card("🎓", "94%", 'of UK undergraduates use generative AI for assessed work, and many fear wrongful accusation. '
                   '<a href="https://www.hepi.ac.uk/2026/08/27/ai-detectors-and-the-fairness-gap-read-the-evidence-before-you-trust-the-score/" target="_blank">HEPI survey, 2026</a>'),
]) + "</div>")
st.caption("Verity's answer: never cite what wasn't retrieved, check every claim against its evidence, and replace detector guesswork "
           "with a verifiable record of who wrote what.")

# ----------------------------------------------------------------------------- benchmarks
st.html('<div class="v-section-title">Benchmark 1: is that reference real?</div>'
        '<div class="v-muted">Labelled reference lists: real papers, a retracted paper, and four kinds of fabrication '
        '(invented paper, fake DOI, real DOI attached to the wrong paper, real title with wrong authors/year). Checked live against Crossref + OpenAlex.</div>')
dev, hold = load("results_references.json"), load("results_references_holdout.json")
cols = st.columns(2, gap="large")
for col, res, name, note in ((cols[0], dev, "Development set", "used while building, so optimistic"),
                             (cols[1], hold, "Held-out set", "written after tuning, run once, no changes since")):
    with col:
        if not res:
            st.info(f"{name}: run `python -m bench.run_reference_bench`")
            continue
        cf = res["confusion"]
        src = "live re-run on this machine" if res.get("_live") else "committed result"
        st.markdown(f"**{name}** · n={res['n']} · {note} · {src} · {res['date']}")
        st.html(C.kpis([("Accuracy", f"{res['accuracy'] * 100:.0f}%", f"{cf['tp'] + cf['tn']}/{res['n']}"),
                        ("Fakes caught", f"{res['recall'] * 100:.0f}%", f"recall · {cf['fn']} missed"),
                        ("Precision", f"{res['precision'] * 100:.0f}%", f"{cf['fp']} real flagged")]))
        cats = res["by_category"]
        st.echarts_chart(C.hbar(list(cats), [round(100 * v["correct"] / v["n"]) for v in cats.values()], max_v=100), height=60 + 34 * len(cats))
        misses = [r for r in res["rows"] if not r["correct"]]
        if misses:
            with st.expander(f"{len(misses)} miss(es), shown, not hidden"):
                st.dataframe(pd.DataFrame(misses)[["id", "truth", "category", "status", "notes"]], hide_index=True, width="stretch")
if st.button("▶ Re-run the held-out reference benchmark live (~20s)"):
    from bench.run_reference_bench import main as ref_main
    with st.spinner("Querying Crossref + OpenAlex…"):
        ref_main("references_holdout", out_dir=LIVE)
    st.rerun()

st.html('<div class="v-section-title">Benchmark 2: does the verifier catch bad claims?</div>'
        '<div class="v-muted">Planted errors, checked with the <b>deterministic layers only</b> (no LLM): the floor you get even with a tiny local model. '
        'The LLM judge adds nuance (overclaiming, scope) on top.</div>')
cl = load("results_claims.json")
if cl:
    st.html(C.kpis([("Errors caught", f"{cl['error_detection_rate'] * 100:.1f}%", "planted errors"),
                    ("False alarms", f"{cl['false_alarm_rate'] * 100:.0f}%", "on correct claims"), ("Cases", cl["n"], cl["date"])]))
    kinds = cl["by_kind"]
    st.echarts_chart(C.hbar([k.replace("_", " ") for k in kinds], [round(100 * v["correct"] / v["n"]) for v in kinds.values()], max_v=100),
                     height=60 + 34 * len(kinds))
if st.button("▶ Re-run claim benchmark"):
    from bench.run_claim_bench import main as claim_main
    claim_main(out_dir=LIVE)
    st.rerun()

# ----------------------------------------------------------------------------- end-to-end leaderboard
st.html('<div class="v-section-title">Benchmark 3: how faithfully does each model write?</div>'
        '<div class="v-muted">The whole pipeline on the same 8 topics (two per writing mode). The first-draft columns show what '
        'the model writes on its own; the final columns show what is left after Verity verifies and repairs. Lower bad-claim '
        'rates and fewer fabricated citations are better.</div>')
_e2e = {}
for d, live in ((BENCH, False), (LIVE, True)):
    for f in sorted(d.glob("results_e2e_*.json")) if d.exists() else []:
        try:
            data = json.loads(f.read_text())
            data["_live"] = live
            _e2e[data.get("label", f.stem)] = data
        except Exception:
            continue
if _e2e:
    rows = []
    for lab, d in _e2e.items():
        sm = d.get("summary", {})
        rows.append({"Writer": d.get("writer", lab) + (" (offline stand-in)" if lab.startswith("demo") else
                                                           " (router, mixed models)" if len(sm.get("served_models") or {}) > 1 else ""),
                     "Topics": f"{sm.get('runs_ok')}/{sm.get('runs')}", "Words asked": d.get("words"),
                     "Trust: first draft": sm.get("first_draft_trust"), "Trust: final": sm.get("final_trust"),
                     "Bad claims: first": f"{(sm.get('bad_claim_rate_first') or 0) * 100:.1f}%",
                     "Bad claims: final": f"{(sm.get('bad_claim_rate_final') or 0) * 100:.1f}%",
                     "Fabricated cites": f"{sm.get('fabricated_citations_first')} → {sm.get('fabricated_citations_final')}",
                     "Avg time (s)": sm.get("avg_seconds"), "Verifier": d.get("verifier", ""), "Research": d.get("research"),
                     # routers can substitute a model; older result files did not record it
                     "Answered by": ", ".join(f"{m} ({n})" for m, n in (sm.get("served_models") or {}).items()) or "not recorded",
                     "Source": "live" if d.get("_live") else "committed",
                     "Date": d.get("date")})
    st.dataframe(pd.DataFrame(rows).sort_values("Trust: first draft", ascending=False), hide_index=True, width="stretch")
    st.caption("The demo row is an extractive stand-in that plants two errors per essay, so its 'first draft' numbers "
               "only show that the verifier catches and repairs them. Real-model rows use a 350-word target and one repair round (demo: 700 words, two rounds), and each model "
               "judged its own writing. 'Router, mixed models' means the endpoint swapped in other models mid-run: see 'Answered by'. "
               "One run of 8 topics per row: treat gaps between models as indicative.")
else:
    st.info("No end-to-end results yet.")
with st.expander("Add your model to the leaderboard"):
    st.markdown("Run the same benchmark with any provider. Results land in `bench/results_e2e_<provider>-<model>.json` "
                "and show up here.")
    st.code("python bench/run_e2e_bench.py --provider ollama --model llama3.1:8b\n"
            "python bench/run_e2e_bench.py --provider lmstudio --model qwen2.5-7b-instruct\n"
            "python bench/run_e2e_bench.py --provider openai --model gpt-4o-mini\n"
            "python bench/run_e2e_bench.py --provider ollama --model llama3.1:8b --verifier-provider openai --verifier-model gpt-4o-mini",
            language="bash")

# ----------------------------------------------------------------------------- playground
st.html('<div class="v-section-title">Try to fool it</div><div class="v-muted">Edit the claim. Change a number, flip a word, cite the '
        'wrong source. The verdict updates using the same engine that checks every essay.</div>')
from bench.run_claim_bench import FIXTURES, build  # noqa: E402

lg, _ = build()
c1, c2 = st.columns([1, 1.3], gap="large")
with c1:
    idx = st.selectbox("Evidence", range(len(FIXTURES)), format_func=lambda i: f"[S{i + 1}] {FIXTURES[i][0]}")
    st.html(f'<div class="v-card"><div class="v-eyebrow">Source S{idx + 1}</div><p style="margin-top:6px">“{E(FIXTURES[idx][1])}”</p></div>')
with c2:
    claim = st.text_area("Your claim", f"{FIXTURES[idx][2]} [S{idx + 1}].", key=f"play_{idx}", height=110)
    rep = verify_essay(f"## Test\n\n{claim}", lg, judge=None)
    if rep.claims:
        c = rep.claims[0]
        meta = STATUS_META[c.status]
        st.html(f'<div class="v-ref" style="border-left:4px solid {meta["color"]}"><div class="badge" style="color:{meta["color"]}">{meta["label"]}</div>'
                f'<div><div class="raw">{E(c.rationale or "No factual claim detected.")}</div>'
                f'<div class="m">overlap {c.lexical:.0%} · numbers missing: {", ".join(c.numbers_missing) or "none"} · method: {c.method}</div></div></div>')

# ----------------------------------------------------------------------------- comparison
st.html('<div class="v-section-title">How it compares</div>')
Y, N, P = '<span class="y">✓</span>', '<span class="n">✗</span>', '<span class="p">~</span>'
rows = [
    ("Use any model (local or cloud)", Y, N, N, Y, Y, Y),
    ("Runs fully on your machine", Y, N, N, Y, P, Y),
    ("Cites only sources it actually retrieved", Y, P, N, Y, Y, Y),
    ("Sentence-level claim verification report", Y, N, N, N, N, N),
    ("Checks references exist (Crossref/OpenAlex)", Y, N, N, N, N, N),
    ("Retraction check", Y, N, N, N, N, N),
    ("Auto-repairs failing sentences, then re-verifies", Y, N, N, N, N, N),
    ("Different model can judge the writer", Y, N, N, P, P, P),
    ("Tamper-evident authorship log", Y, N, Y, N, N, N),
    ("Writing coach (feedback, not ghost-writing)", Y, P, Y, N, N, N),
    ("Modes: student / academic / blog / general", Y, P, P, P, N, N),
]
head = ["", "Verity", "General AI chat apps", "Grammarly (+Authorship)", "GPT Researcher", "Stanford STORM", "Local Deep Research"]
tbl = '<table class="v-table"><tr>' + "".join(f'<th class="{"us" if i == 1 else ""}">{h}</th>' for i, h in enumerate(head)) + "</tr>"
for r in rows:
    tbl += "<tr>" + "".join(f'<td class="{"us" if i == 1 else ""}">{x}</td>' for i, x in enumerate(r)) + "</tr>"
tbl += "</table>"
st.html(f'<div style="overflow-x:auto;-webkit-overflow-scrolling:touch">{tbl}</div>')
st.caption("✓ yes · ~ partial, configurable or depends on plan/mode · ✗ not offered as far as public docs show (Dec 2026). "
           "Competitor features change often; corrections welcome. Verity's column is what this repo does today.")

# ----------------------------------------------------------------------------- honesty
st.html('<div class="v-section-title">What we don\'t claim</div>')
st.markdown("""
- **Verification ≠ truth.** Verity checks that a claim matches the source it cites. If the source is wrong, the claim will be "supported" and still wrong. Credibility scores and retraction checks reduce, not remove, that risk.
- **Abstract-level evidence.** Scholarly APIs mostly return abstracts; full-text claims buried in a paper's body can be marked *unsupported*. Upload the PDF to use the full text.
- **Benchmarks are small and partly synthetic.** Benchmark 2 uses evidence written for the test; Benchmark 1's development set was used while tuning (the held-out set was not). Both are in `bench/` so anyone can extend them.
- **The deterministic floor misses subtle errors**, such as overclaiming ("proves" vs "suggests") or scope shifts. That is the LLM judge's job, and its quality depends on the model you connect.
- **Known miss:** arXiv-only preprints without a DOI can be reported as *not found* (see held-out misses).
- **Provenance is evidence, not proof.** A hash chain shows the log wasn't altered after the fact; it can't stop someone retyping AI text by hand.
""")
st.mermaid_chart("""
flowchart TB
  subgraph Models["Any model · role-routed"]
    W[Writer] --- V[Verifier / judge] --- R[Researcher] --- K[Coach]
  end
  subgraph Evidence
    OA[(OpenAlex)] & CR[(Crossref)] & AX[(arXiv)] & UP[(Your PDFs)] --> L[Evidence ledger]
  end
  L --> W
  W --> D[Draft]
  D --> V1[Ledger check] --> V2[Number + polarity check] --> V3[Lexical support] --> V4[LLM judge]
  V4 --> REP[Targeted repair] --> D
  V4 --> OUT[Essay + trust report + provenance]
""")
