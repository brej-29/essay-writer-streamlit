import html
import json

import pandas as pd
import streamlit as st

from verity.jsonutil import conform
from verity.research import backends as B
from verity.research.backends import file_to_text
from verity.ui import components as C
from verity.ui.state import get_router, get_store, model_chip_html, research_env
from verity.verify.references import STATUS_INFO, ParsedRef, check_references, parse_reference, split_references

store = get_store()
ss = st.session_state
E = html.escape

SAMPLE = """References

LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. Nature, 521(7553), 436-444. https://doi.org/10.1038/nature14539

Smith, J., & Patel, R. (2019). The cognitive effects of smartphone notifications on adolescent sleep quality: A longitudinal study. Journal of Adolescent Health, 64(3), 112-120. https://doi.org/10.1016/j.jadohealth.2019.01.044

Watson, J. D., & Crick, F. H. (1953). Molecular structure of nucleic acids: A structure for deoxyribose nucleic acid. Nature, 171, 737-738. https://doi.org/10.1038/nature14539

Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. Advances in Neural Information Processing Systems, 30.

Johnson, M. (2021). Quantum entanglement as a framework for organizational leadership resilience. Harvard Business Review, 99(2), 45-58.
"""

st.html(C.page_header("Citation checker", "Is that reference real?",
                      "Paste any reference list (from ChatGPT, a student paper, a manuscript) and Verity checks every entry against "
                      "Crossref and OpenAlex: does it exist, does the DOI point to it, do authors and year match, was it retracted?",
                      model_chip_html()))

with st.container(border=True):
    c1, c2 = st.columns([3, 1])
    with c2:
        if st.button("Load a sample with planted fakes", width="stretch"):
            ss.ref_text = SAMPLE
        up = st.file_uploader("…or upload a document", type=["pdf", "docx", "txt", "md"], key="ref_up")
        if up is not None and ss.get("_ref_up") != up.name:
            ss._ref_up = up.name
            ss.ref_text = file_to_text(up.name, up.getvalue())
        use_llm = st.toggle("Use the model to parse messy lists", False, help="Default parsing is rule-based (works for APA/MLA/Chicago/IEEE/Harvard).")
    with c1:
        st.text_area("References", key="ref_text", height=260, label_visibility="collapsed",
                     placeholder="Paste a reference list or a whole paper. Verity finds the bibliography automatically.")
    go = st.button("🔎 Check references", type="primary", width="stretch", disabled=not (ss.get("ref_text") or "").strip())

if go:
    raws = split_references(ss.ref_text)
    refs = [parse_reference(r) for r in raws]
    if use_llm or not refs:
        from verity import prompts
        data = get_router().get("research").complete_json("You parse bibliographies.", prompts.REF_PARSE.format(text=ss.ref_text[:12000]),
                                                           purpose="refs:parse", shape={"references": [dict]})
        rows = [conform(x, {"raw": str, "title": str, "authors": [str], "year": str, "doi": str}) for x in data.get("references", [])]
        llm_refs = [ParsedRef(raw=x.get("raw", ""), title=x.get("title", ""), authors=x.get("authors", []),
                              year=int(x["year"][:4]) if x.get("year", "")[:4].isdigit() else None, doi=x.get("doi"))
                    for x in rows if x.get("title")]
        if llm_refs:
            refs = llm_refs
    if not refs:
        st.warning("No references found. Make sure each entry has a year or DOI.")
        st.stop()
    bar = st.progress(0.0, text=f"Checking {len(refs)} references against Crossref + OpenAlex…")
    with B.using_env(research_env()):
        results = check_references(refs, progress=lambda d, n: bar.progress(d / n, text=f"Checked {d}/{n}"))
    bar.empty()
    ss.ref_results = [r.to_dict() for r in results]
    store.save_ref_check(ss.ref_results)

res = ss.get("ref_results")
if res:
    cnt = {k: sum(1 for r in res if r["status"] == k) for k in STATUS_INFO}
    st.html(C.kpis([("Checked", len(res), "references"), ("Verified", cnt["verified"], "exist & match"),
                    ("Likely fabricated", cnt["not_found"], "no record anywhere"),
                    ("Wrong DOI", cnt["doi_mismatch"], "DOI points elsewhere"),
                    ("Details differ", cnt["mismatch"], "year/author/title"), ("Retracted", cnt["retracted"], "")]))
    st.space("small")
    for r in res:
        m = r.get("match") or {}
        detail = ""
        weak = r["status"] == "not_found" and (m.get("title_sim") or 0) < 0.6  # don't suggest an unrelated paper
        if m and not weak:
            link = m.get("url") or (f"https://doi.org/{m['doi']}" if m.get("doi") else "")
            detail = (f'Closest record: <b>{E(m.get("title", "")[:140])}</b> · {E(", ".join(m.get("authors", [])[:3]))} · {m.get("year")} '
                      f'{("· <a href=" + chr(34) + E(link) + chr(34) + " target=_blank>" + E(m.get("doi") or link) + "</a>") if link else ""}'
                      f'{" · title similarity " + str(m.get("title_sim")) if m.get("title_sim") is not None else ""}')
        notes = " · ".join(E(n) for n in r.get("notes", []))
        st.html(f'<div class="v-ref" style="border-left:4px solid {r["color"]}"><div class="badge" style="color:{r["color"]}">{E(r["label"])}'
                f'<div class="v-muted" style="font-weight:500;text-transform:none;letter-spacing:0">confidence {r["confidence"]:.2f}</div></div>'
                f'<div><div class="raw">{E(r["ref"]["raw"])}</div><div class="m">{detail}</div>'
                f'<div class="m" style="color:#fbbf24">{notes}</div></div></div>')
    df = pd.DataFrame([{"status": r["status"], "reference": r["ref"]["raw"], "closest_title": (r.get("match") or {}).get("title"),
                        "closest_doi": (r.get("match") or {}).get("doi"), "notes": "; ".join(r.get("notes", []))} for r in res])
    c1, c2 = st.columns(2)
    c1.download_button("Download CSV", df.to_csv(index=False), "reference_check.csv", width="stretch")
    c2.download_button("Download JSON", json.dumps(res, indent=2), "reference_check.json", width="stretch")
else:
    st.html('<div class="v-grid" style="margin-top:16px">' + "".join(
        f'<div class="v-card"><h3 style="color:{c}">{E(lbl)}</h3><p>{E(d)}</p></div>' for k, (lbl, c, d) in STATUS_INFO.items() if k != "error") + "</div>")
