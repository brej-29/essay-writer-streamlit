import html
import json
import time
from dataclasses import asdict

import pandas as pd
import streamlit as st

from verity import export as X
from verity.citations import final_markdown
from verity.llm import LLMError
from verity.pipeline import STAGE_LABELS, STAGES, Pipeline, WriteConfig
from verity.provenance import ProvenanceLog, authorship, report_markdown, verify_chain
from verity.research import backends as B
from verity.research.sources import Ledger
from verity.styles import CITATION_STYLES, EVIDENCE_RULES, LENGTHS, MODES, RESEARCH_DEPTHS
from verity.textutil import word_count
from verity.ui import components as C
from verity.ui.state import get_router, get_store, model_chip_html, research_env
from verity.verify.claims import STATUS_META, verify_essay

store = get_store()
ss = st.session_state
E = html.escape
for _k in [k for k in list(ss.keys()) if k in ("topic", "mode_sel", "audience", "length", "depth", "dois", "extra", "polish",
                                               "repairs", "rule", "voice_sel") or str(k).startswith(("backends_", "cstyle_"))]:
    ss[_k] = ss[_k]  # re-assigning keeps the value even while the compose form is hidden

EXAMPLES = {
    "🎓 Student": ("Argumentative essay: Should schools ban smartphones during the school day? Take a clear position.", "student"),
    "🔬 Academic": ("Literature review: what does the evidence say about the effectiveness of retrieval practice for long-term learning?", "academic"),
    "✨ Blog": ("Blog post: Is intermittent fasting actually better for weight loss than ordinary calorie restriction?", "blog"),
    "🖋️ General": ("Explainer: how do microplastics get into the human body, and what do we actually know about their health effects?", "general"),
}

st.html(C.page_header("Write Studio", "Draft with evidence",
                      "Every factual sentence is checked against the source it cites. Hover the finished essay to see the proof.",
                      model_chip_html()))


# =====================================================================================
# Compose
# =====================================================================================

def compose() -> None:
    with st.container(border=True):
        st.markdown("##### What do you want to write?")
        pick = st.pills("Examples · click one to fill the topic", list(EXAMPLES), key="example_pick")
        if pick and ss.get("_last_pick") != pick:
            ss._last_pick = pick
            ss.topic, ss.mode_sel = EXAMPLES[pick]
        st.text_area("Topic, question or full assignment brief", key="topic", height=120,
                     placeholder="e.g. 'Write a 1,000-word argumentative essay on whether nuclear power is essential for decarbonisation.' "
                                 "Paste the full assignment prompt or rubric if you have one.",
                     label_visibility="collapsed")

    st.markdown("##### Who is it for?")
    ss.setdefault("mode_sel", "student")
    mode = st.segmented_control("Mode", list(MODES), key="mode_sel", required=True,
                                format_func=lambda k: f"{MODES[k]['icon']}  {MODES[k]['label']}", label_visibility="collapsed",
                                width="stretch")
    m = MODES[mode or "general"]
    st.html(f'<div class="v-card" style="border-color:{m["color"]}55;padding:16px 20px">'
            f'<div style="display:flex;gap:16px;align-items:center"><div class="v-icon" style="background:{m["color"]}33">{m["icon"]}</div>'
            f'<div><b style="font-size:1.05rem">{m["label"]}</b> <span class="v-muted">· {m["tagline"]}</span><br>'
            f'<span class="v-muted" style="font-size:.86rem">Structure: {m["structure"]} · Evidence rule: <b>{m["evidence_rule"]}</b> · '
            f'Default style: {m["citation_style"]}</span></div></div></div>')

    c1, c2, c3 = st.columns([1.3, 1.2, 1])
    with c1:
        defaults = {"student": "Teacher / examiner", "academic": "Researchers in the field", "blog": "Curious general readers",
                    "general": "Intelligent general readers"}
        # follow the mode unless the user typed their own audience
        if not ss.get("audience") or ss.get("audience") in defaults.values():
            ss.audience = defaults[mode or "general"]
        st.text_input("Audience", key="audience")
    with c2:
        ss.setdefault("length", "Standard (~1000 words)")
        st.select_slider("Length", options=list(LENGTHS), key="length")
    with c3:
        ss.setdefault(f"cstyle_{mode}", m["citation_style"])
        st.selectbox("Citation style", CITATION_STYLES, key=f"cstyle_{mode}")

    st.markdown("##### Research")
    rc1, rc2 = st.columns([1, 1.6])
    with rc1:
        ss.setdefault("depth", "quick")
        depth = st.segmented_control("Depth", list(RESEARCH_DEPTHS), key="depth", required=True,
                                     format_func=lambda k: RESEARCH_DEPTHS[k]["label"], width="stretch")
        st.caption(RESEARCH_DEPTHS[depth or "quick"]["desc"])
    with rc2:
        ss.setdefault(f"backends_{mode}", list(m["backends"]))
        st.pills("Search in", list(B.BACKENDS), selection_mode="multi", key=f"backends_{mode}",
                 format_func=lambda k: B.BACKENDS[k]["label"], disabled=(depth == "off"))
        st.caption("Scholarly sources are free and need no key. Web search (SearXNG/Tavily/Brave) is optional; configure it in Models.")

    with st.expander("📎 Bring your own sources (PDFs, notes, DOIs)", expanded=False):
        st.file_uploader("Upload sources", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True, key="uploads",
                         help="Your files are read locally and become citable sources [S#].")
        st.text_area("DOIs (one per line)", key="dois", height=80, placeholder="10.1038/nature14539")

    with st.expander("⚙️ Advanced", expanded=False):
        a1, a2, a3 = st.columns(3)
        with a1:
            ss.setdefault("repairs", 2)
            st.slider("Repair rounds", 0, 4, key="repairs", help="How many verify → fix loops to run on failing sentences.")
        with a2:
            ss.setdefault("polish", True)
            st.toggle("Editorial polish (kept only if accuracy holds)", key="polish")
        with a3:
            st.selectbox("Evidence strictness", ["mode default"] + list(EVIDENCE_RULES), key="rule")
        profiles = store.list_profiles()
        st.selectbox("Write in a saved voice", ["(none)"] + [p["name"] for p in profiles], key="voice_sel",
                     help="Create voice profiles in the Coach tab from your own writing samples.")
        st.text_area("Extra instructions", key="extra", height=70, placeholder="e.g. 'UK spelling', 'include a counter-argument paragraph'")
        if mode == "student":
            st.info("🎓 " + MODES["student"]["integrity_note"])

    go = st.button("✨  Research, write & verify", type="primary", width="stretch", disabled=not (ss.get("topic") or "").strip(),
                   shortcut="ctrl+enter")
    if go:
        # Build the config now (uploads are readable only while their widget is on screen), then rerun into a
        # dedicated run view, so the compose form gets out of the way while the pipeline works.
        cfg = build_config(mode or "general", depth or "quick")
        ss.pending_run = asdict(cfg)
        st.rerun()


def _user_sources() -> list:
    out = []
    for f in ss.get("uploads") or []:
        try:
            out.append(B.upload_to_source(f.name, f.getvalue()).to_dict())
        except Exception as e:  # noqa: BLE001
            st.warning(f"Could not read {f.name}: {e}")
    for line in (ss.get("dois") or "").splitlines():
        if line.strip():
            try:
                s = B.resolve_doi(line.strip())
                if s:
                    out.append(s.to_dict())
                else:
                    st.warning(f"DOI not found: {line.strip()}")
            except Exception as e:  # noqa: BLE001
                st.warning(f"DOI lookup failed for {line.strip()}: {e}")
    return out


ICONS = {"stage": "▶", "research_plan": "🗺️", "research_round": "🔁", "search": "🔎", "source": "📄", "warn": "⚠️",
         "research_gaps": "🧩", "section_start": "✍️", "repair_fix": "🔧", "repair_round": "🛡️", "models": "🧠", "info": "🧹"}


def _feed_text(ev: dict) -> str | None:
    t = ev["type"]
    if t == "models":
        mm = ev["models"]
        return f"Writer <b>{E(mm['writer'])}</b> · judge <b>{E(mm['verifier'])}</b> · research <b>{E(mm['research'])}</b>"
    if t == "stage":
        lab = STAGE_LABELS.get(ev["stage"], ev["stage"])
        if ev["status"] == "start":
            return f"<b>{lab}</b> started"
        extra = ""
        if ev["stage"] == "research":
            extra = f" · {ev.get('n_sources', 0)} sources in ledger"
        if ev["stage"] == "verify" and ev.get("report"):
            extra = f" · trust {ev['report']['score']} ({ev['report']['grade']})"
        if ev["stage"] == "draft":
            extra = f" · {ev.get('words', 0)} words"
        return f"<b>{lab}</b> {ev['status']}{extra}"
    if t == "research_plan":
        return f"Planned {len(ev['sub_questions'])} sub-questions"
    if t == "research_round":
        return f"Round {ev['round']}/{ev['of']}: " + " · ".join(f"<i>{E(q)}</i>" for q in ev["queries"])
    if t == "search":
        return f"{E(ev['backend'])} ← <i>{E(ev['query'][:60])}</i> → {ev['n']} results"
    if t == "source":
        s = ev["source"]
        return f"<b>[{s['sid']}]</b> {E(s['title'][:90])} <span class='v-muted'>({s.get('year') or 'n.d.'}, {E(s.get('origin', ''))})</span>"
    if t == "warn":
        return f"<span style='color:#fbbf24'>{E(ev['message'])}</span>"
    if t == "info":
        return E(ev["message"])
    if t == "research_gaps":
        return "Gaps: " + (E("; ".join(ev.get("gaps", [])[:3])) or "none") + (" → new queries" if ev.get("queries") else "")
    if t == "section_start":
        return f"Drafting §{ev['index'] + 1}/{ev['total']}: <b>{E(ev['heading'])}</b>"
    if t == "repair_fix":
        return (f"<b>{E(ev['action'])}</b> ({E(STATUS_META.get(ev['status'], {}).get('label', ev['status']))}): "
                f"<del>{E(ev['before'][:90])}</del>" + (f" → <ins>{E(ev['after'][:90])}</ins>" if ev.get("after") else ""))
    if t == "repair_round":
        return f"Repair round {ev['round']}: {ev['changed']} sentences changed → trust <b>{ev['score']}</b> ({ev['grade']})"
    return None


def build_config(mode: str, depth: str) -> WriteConfig:
    rule = ss.get("rule")
    voice = None
    if ss.get("voice_sel") and ss.voice_sel != "(none)":
        voice = next((p["voice"] for p in store.list_profiles() if p["name"] == ss.voice_sel), None)
    with st.spinner("Reading your sources…"):
        user_sources = _user_sources()
    cfg = WriteConfig(topic=ss.topic.strip(), mode=mode, audience=ss.get("audience", ""), words=LENGTHS[ss.length],
                      citation_style=ss.get(f"cstyle_{mode}", MODES[mode]["citation_style"]), research_depth=depth,
                      backends=list(ss.get(f"backends_{mode}") or MODES[mode]["backends"]), repair_rounds=ss.get("repairs", 2),
                      polish=ss.get("polish", True), evidence_rule=None if rule in (None, "mode default") else rule,
                      voice_profile=voice, voice_profile_name=ss.get("voice_sel"), extra_instructions=ss.get("extra", ""),
                      user_sources=user_sources)
    return cfg


def _stop_run() -> None:
    pipe = ss.get("_active_pipe")
    if pipe is not None:
        pipe.cancel()
    ss.run_cancelled = True


def run_view(cfg: WriteConfig) -> None:
    m = MODES.get(cfg.mode, MODES["general"])
    h1, h2 = st.columns([5, 1])
    h1.html(f'<div class="v-card" style="padding:14px 18px"><div class="v-eyebrow">Working on</div>'
            f'<div style="font-size:1.05rem;margin-top:4px">{E(cfg.topic[:220])}</div>'
            + C.chips([(f"{m['icon']} {m['label']}", ""), (f"research: {cfg.research_depth}", "cyan"),
                       (f"~{cfg.words} words", "gray"), (cfg.citation_style, "gray")]) + "</div>")
    h2.button("⏹ Stop", on_click=_stop_run, width="stretch", help="Stops at the next checkpoint. Your settings are kept.")
    pipe = Pipeline(cfg, get_router(), research_env=research_env())
    ss._active_pipe = pipe
    state = {s: "pending" for s in STAGES}
    rows: list = []
    sections: dict = {}
    n_sources = 0

    step_ph = st.empty()
    prog_ph = st.empty()
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        st.markdown("###### Live activity")
        feed_box = st.container(height=470, border=True)
        feed_ph = feed_box.empty()
        src_ph = st.empty()
    with right:
        st.markdown("###### Live draft")
        draft_box = st.container(height=560, border=True)
        draft_ph = draft_box.empty()
    step_ph.html(C.stepper(STAGES, STAGE_LABELS, state, pipe.timings))
    last = 0.0
    result = None
    for ev in pipe.stream():
        t = ev["type"]
        if t == "stage":
            state[ev["stage"]] = "active" if ev["status"] == "start" else ev["status"]
            step_ph.html(C.stepper(STAGES, STAGE_LABELS, state, pipe.timings))
        if t == "source":
            n_sources += 1
            src_ph.html(C.kpis([("Sources in ledger", n_sources, "registry-verified first")]))
        if t == "verify_progress":
            prog_ph.progress(ev["done"] / max(1, ev["total"]), text=f"Verifying claims {ev['done']}/{ev['total']}")
        if t == "token":
            sections[ev["index"]] = sections.get(ev["index"], "") + ev["text"]
            if time.time() - last > 0.12:
                draft_ph.markdown("\n\n".join(sections[k] for k in sorted(sections)) + " ▍")
                last = time.time()
        if t == "section_done":
            sections[ev["index"]] = ev["text"]
            draft_ph.markdown("\n\n".join(sections[k] for k in sorted(sections)))
        if t == "error":
            ss.pop("_active_pipe", None)
            st.error(f"**The run failed.** {ev['message']}")
            if "Demo" not in str(get_router().describe()):
                st.info("Check the model connection in **Models** (Test connection), or switch to the Demo model.")
            st.button("← Back to the editor", key="back_after_error")
            return
        if t == "cancelled":
            ss.pop("_active_pipe", None)
            ss.run_cancelled = True
            st.rerun()
        txt = _feed_text(ev)
        if txt:
            rows.append({"icon": ICONS.get(t, "•"), "text": txt, "ts": ev["ts"]})
            feed_ph.html(C.feed(rows))
        if t == "done":
            result = ev["result"]
    ss.pop("_active_pipe", None)
    if result:
        result["activity"] = [{"icon": r["icon"], "text": r["text"], "ts": r["ts"]} for r in rows]
        store.save_run(result)
        ss.write_result = result
        st.toast(f"Done · trust {result['verification']['score']} ({result['verification']['grade']})", icon="✅")
        time.sleep(0.4)
        st.rerun()


# =====================================================================================
# Results
# =====================================================================================

def _paper_html(md: str) -> str:
    parts = []
    in_refs = False
    for kind, text in X.md_to_blocks(md):
        t = X._md_inline_to_html(text)
        if kind.startswith("h"):
            if kind == "h2" and text.strip() in ("References", "Works Cited", "Bibliography"):
                in_refs = True
                parts.append('<div class="refs">')
            parts.append(f"<{kind}>{t}</{kind}>")
        elif kind == "li":
            parts.append(f"<p>• {t}</p>")
        else:
            parts.append(f"<p>{t}</p>")
    if in_refs:
        parts.append("</div>")
    return '<div class="v-paper">' + "".join(parts) + "</div>"


def render_result(r: dict) -> None:
    v = r["verification"]
    cfg = r["config"]
    m = MODES.get(cfg["mode"], MODES["general"])
    counts = v["counts"]
    checked = sum(n for k, n in counts.items() if k != "opinion")
    hist = r.get("verification_history", [])
    first = hist[0] if hist else {"score": v["score"], "counts": counts}
    caught = sum(first["counts"].get(k, 0) for k in ("fabricated_citation", "unsupported", "contradicted", "partial", "needs_citation"))

    top1, top2 = st.columns([5, 1.2])
    with top1:
        st.html(f'<div class="v-serif" style="font-size:2.2rem;font-weight:800;line-height:1.15">{E(r["title"])}</div>'
                f'<div class="v-muted" style="margin:.3rem 0 .2rem">{E(r.get("thesis", ""))}</div>' +
                C.chips([(f"{m['icon']} {m['label']}", ""), (f"{r['words']} words", "gray"), (cfg["citation_style"], "gray"),
                         (f"research: {cfg['research_depth']}", "cyan"), (f"✍️ {r['models']['writer']}", "green"),
                         (f"⚖️ {r['models']['verifier']}", "pink")] +
                        ([(f"🗣️ voice: {cfg['voice_profile_name']}", "amber")] if cfg.get("voice_profile") else [])))
    with top2:
        if st.button("➕ New piece", width="stretch", type="primary"):
            ss.pop("write_result", None)
            st.rerun()

    if str(r.get("models", {}).get("writer", "")).startswith("Demo"):
        st.info("**Demo model.** This draft was written by Verity's offline stand-in, not a real LLM. It quotes sources "
                "extractively and **deliberately plants two errors** (an uncited statistic and an unsupported figure) so you "
                "can watch the verifier catch and repair them. Connect a real model in **Models** to judge actual writing quality.",
                icon="🧪")
    g, k = st.columns([1, 2.2], gap="large")
    with g:
        st.echarts_chart(C.gauge(v["score"], v["grade"]), height=250)
    with k:
        st.html(C.kpis([
            ("Claims checked", checked, f"{counts.get('supported', 0)} fully supported"),
            ("Caught & handled", caught, "in the first draft"),
            ("Sources", f"{len(r.get('cited_order', []))}/{len(r['sources'])}", "cited / in ledger"),
            ("First draft → final", f"{first['score']:.0f}→{v['score']:.0f}", "trust score"),
        ]))
        if len(hist) > 1:
            st.echarts_chart(C.history_line(hist), height=170)

    tabs = st.tabs(["📄 Essay", "🛡️ Trust report", "📚 Sources", "🔭 Research", "🕓 Versions & fixes",
                    "✍️ Edit & provenance", "⬇️ Export", "⚙️ Run details"])

    ledger = Ledger.from_list(r["sources"])
    with tabs[0]:
        c1, c2 = st.columns([1, 1])
        with c1:
            hl = st.toggle("Show verification highlights", True, key="hl")
        with c2:
            style = st.selectbox("Citation style", CITATION_STYLES, index=CITATION_STYLES.index(cfg["citation_style"]),
                                 key="view_style", disabled=hl, label_visibility="collapsed")
        body = r.get("human_final") or r["final_markdown"]
        if hl:
            st.html(C.legend())
            st.html(C.annotated_essay(body, v["claims"], r["sources"]))
        else:
            rendered, _ = final_markdown(body, ledger, style)
            st.html(_paper_html(rendered))

    with tabs[1]:
        a, b = st.columns([1, 1.6], gap="large")
        with a:
            st.echarts_chart(C.donut(counts), height=320)
            if v.get("source_flags"):
                for f in v["source_flags"]:
                    st.warning(f["message"])
            st.caption(f"Judge: {v['judge']}. Deterministic layers: ledger check, number check, lexical overlap, retraction and year checks.")
        with b:
            flagged = [c for c in v["claims"] if c["status"] not in ("supported", "opinion")]
            if not flagged:
                st.success(f"All {checked} checkable claims in the final text are supported by their cited evidence.")
            for c in flagged:
                meta = STATUS_META[c["status"]]
                with st.container(border=True):
                    st.html(f'<span class="v-chip" style="border-color:{meta["color"]};color:{meta["color"]}">{meta["label"]}</span> '
                            f'<span class="v-muted">§ {E(c["section"])}</span><div style="margin-top:8px">{E(c["sentence"])}</div>'
                            f'<div class="v-muted" style="font-size:.85rem;margin-top:6px">{E(c["rationale"])}</div>')
        flt = st.pills("Filter", [k for k in STATUS_META if counts.get(k)], selection_mode="multi",
                       format_func=lambda k: f"{STATUS_META[k]['label']} ({counts.get(k, 0)})", key="claim_filter")
        rows = [{"Status": STATUS_META[c["status"]]["label"], "Sentence": c["sentence"], "Cites": ", ".join(c["cited"]),
                 "Lexical": c["lexical"], "Method": c["method"], "Why": c["rationale"], "Evidence": c["evidence"][:300]}
                for c in v["claims"] if not flt or c["status"] in flt]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=380,
                     column_config={"Lexical": st.column_config.ProgressColumn("Overlap", min_value=0, max_value=1, format="%.2f"),
                                    "Sentence": st.column_config.TextColumn(width="large")})

    with tabs[2]:
        cited_only = st.toggle("Only sources cited in the final text", False)
        order = r.get("cited_order", [])
        srcs = [s for s in r["sources"] if not cited_only or s["sid"] in order]
        num = {sid: i + 1 for i, sid in enumerate(order)}
        st.html('<div class="v-grid">' + "".join(C.source_card(s, num.get(s["sid"])) for s in srcs) + "</div>")
        if not srcs:
            st.info("No sources. Turn research on or upload your own sources.")

    with tabs[3]:
        rs = r.get("research", {})
        stt = rs.get("stats", {})
        st.html(C.kpis([("Queries run", stt.get("queries", 0), ""), ("Results scanned", stt.get("results", 0), ""),
                        ("Kept in ledger", len(r["sources"]), "ranked by relevance + credibility"),
                        ("Notes with verified quotes", stt.get("notes_verified", 0), f"{stt.get('notes_rejected', 0)} rejected"),
                        ("Retracted excluded", stt.get("retracted_excluded", 0), "")]))
        st.markdown("**Sub-questions**")
        for q in rs.get("sub_questions", []):
            st.markdown(f"- {q}")
        if rs.get("queries"):
            st.html("<b>Queries</b>" + C.chips([(q, "cyan") for q in rs["queries"]]))
        notes = rs.get("notes", [])
        if notes:
            st.markdown("**Evidence notes** (each quote was confirmed to exist verbatim in its source)")
            st.dataframe(pd.DataFrame([{"Source": n["sid"], "Passage": n.get("pid"), "Finding": n.get("finding"), "Quote": n.get("quote")}
                                       for n in notes]), hide_index=True, width="stretch")
        with st.expander("Outline"):
            st.json(r.get("outline", {}), expanded=2)

    with tabs[4]:
        drafts = r.get("drafts", [])
        if r.get("human_final"):
            drafts = drafts + [{"label": "Your edit", "markdown": r["human_final"]}]
        labels = [d["label"] for d in drafts]
        if len(drafts) > 1:
            c1, c2 = st.columns(2)
            a_lab = c1.selectbox("From", labels, index=0)
            b_lab = c2.selectbox("To", labels, index=len(labels) - 1)
            da = next(d["markdown"] for d in drafts if d["label"] == a_lab)
            db = next(d["markdown"] for d in drafts if d["label"] == b_lab)
            ds = C.diff_stats(da, db)
            d1, d2 = st.columns([3, 1])
            d1.html(C.chips([(f"{ds['changed']} paragraph(s) changed", "amber"), (f"{ds['added']} added", "green"),
                             (f"{ds['removed']} removed", "pink"), (f"{ds['unchanged']} unchanged", "gray")]))
            only = d2.toggle("Changed only", value=True, key="diff_changed_only")
            st.html(C.diff_html(da, db, changed_only=only))
        else:
            st.info("Only one version: the first draft passed verification without repairs.")
        if r.get("fixes"):
            st.markdown("**Every repair the verifier triggered**")
            for f in r["fixes"]:
                meta = STATUS_META.get(f["status"], {"label": f["status"], "color": "#94a3b8"})
                st.html(f'<div class="v-ref"><div class="badge" style="color:{meta["color"]}">{meta["label"]}<br>'
                        f'<span class="v-muted">→ {E(f["action"])}</span></div><div><div class="raw"><del style="color:#fca5a5">{E(f["before"])}</del></div>'
                        f'<div class="raw" style="margin-top:6px;color:#a7f3d0">{E(f["after"]) or "<i>(removed)</i>"}</div>'
                        f'<div class="m">{E(f.get("why", ""))}</div></div></div>')

    with tabs[5]:
        prov = ProvenanceLog.from_dict(r.get("provenance", {}))
        current = r.get("human_final") or r["final_markdown"]
        st.markdown("Edit the text below. Keep `[S#]` markers on factual sentences. Saving re-verifies your changes and "
                    "records them in the provenance log as **human** edits.")
        edited = st.text_area("Your version", current, height=420, key=f"edit_{r['run_id']}", label_visibility="collapsed")
        if st.button("💾 Save my edits & re-verify", type="primary"):
            with st.spinner("Re-verifying your version…"):
                router = get_router(r["run_id"])
                rep = verify_essay(edited, ledger, router.get("verifier"),
                                   cfg.get("evidence_rule") or MODES[cfg["mode"]]["evidence_rule"])
            prov.add("human", "edit", edited, words=word_count(edited), score=rep.score)
            r["human_final"] = edited
            r["verification"] = rep.to_dict()
            r["verification_history"] = hist + [{"stage": "Your edit", "score": rep.score, "grade": rep.grade, "counts": rep.counts}]
            r["provenance"] = prov.to_dict()
            r["rendered_markdown"], r["cited_order"] = final_markdown(edited, ledger, cfg["citation_style"])
            r["words"] = word_count(edited)
            store.save_run(r)
            ss.write_result = r
            st.rerun()
        a = authorship(current, prov.ai_versions)
        chain = verify_chain(r.get("provenance", {}).get("events", []))
        st.html(C.kpis([("Your words", a["human_words"], f"{a['human_pct']}% of final"), ("From AI", a["ai_words"], "3+ word runs matched"),
                        ("Log events", len(prov.events), "hash-chained"),
                        ("Chain integrity", "✓ valid" if chain["valid"] else "✗ broken", f"head {chain.get('head', '')[:10]}")]))
        st.html(C.authorship_html(a["spans"], a["human_pct"]))
        with st.expander("Timeline"):
            for e in prov.events:
                st.markdown(f"`{time.strftime('%H:%M:%S', time.localtime(e.ts))}` **{e.actor}** · {e.action} · "
                            f"`{e.hash[:12]}` {('· ' + json.dumps({k: v for k, v in e.detail.items() if not isinstance(v, (list, dict))})) if e.detail else ''}")
        st.download_button("Download provenance report (.md)", report_markdown(prov, current, r["title"]),
                           file_name="provenance.md", icon=":material/receipt_long:")

    with tabs[6]:
        style = st.selectbox("Citation style for export", CITATION_STYLES, index=CITATION_STYLES.index(cfg["citation_style"]), key="exp_style")
        body = r.get("human_final") or r["final_markdown"]
        md, _ = final_markdown(body, ledger, style)
        slug = "".join(ch if ch.isalnum() else "_" for ch in r["title"].lower())[:40] or "essay"
        c = st.columns(5)
        c[0].download_button("Markdown", md, f"{slug}.md", width="stretch", icon=":material/description:")
        c[1].download_button("Word", X.to_docx(md, r["title"]), f"{slug}.docx", width="stretch", icon=":material/article:")
        c[2].download_button("PDF", X.to_pdf(md, r["title"]), f"{slug}.pdf", width="stretch", icon=":material/picture_as_pdf:")
        c[3].download_button("HTML", X.to_html(md, r["title"], v), f"{slug}.html", width="stretch", icon=":material/language:")
        c[4].download_button("Trust report", X.trust_report_markdown(r), f"{slug}_trust.md", width="stretch", icon=":material/verified:")
        st.download_button("📦 Full evidence bundle (essay + sources + verification + versions + provenance)",
                           X.bundle_zip({**r, "rendered_markdown": md}), f"{slug}_bundle.zip", type="primary", width="stretch")
        with st.expander("Preview"):
            st.markdown(md)

    with tabs[7]:
        st.markdown("**Models by role**")
        st.json(r.get("models", {}))
        tm = {k: v for k, v in r.get("timings", {}).items() if isinstance(v, (int, float)) and v < 10000}
        if tm:
            st.echarts_chart(C.hbar([STAGE_LABELS.get(k, k) for k in tm], [round(v, 1) for v in tm.values()],
                                    max_v=max(tm.values()) * 1.15 or 1), height=260)
        calls = r.get("calls", [])
        if calls:
            df = pd.DataFrame(calls)
            st.html(C.kpis([("LLM calls", len(df), ""), ("Input tokens", int(df["input_tokens"].fillna(0).sum()), ""),
                            ("Output tokens", int(df["output_tokens"].fillna(0).sum()), ""),
                            ("Model time", f"{df['latency_s'].sum():.1f}s", "")]))
            st.dataframe(df, hide_index=True, width="stretch")
        with st.expander("Activity log"):
            st.html(C.feed(r.get("activity", []), limit=400))


# Two slots. The compose form and results live in the first; a run draws in the second while the first is turned
# into an empty element. Changing the element type forces Streamlit to drop the old form at once, instead of
# leaving faded copies of it on screen for the whole (long) run.
_main, _run = st.empty(), st.empty()
if ss.get("pending_run") and not ss.get("write_result"):
    _main.empty()
    with _run.container():
        run_view(WriteConfig(**ss.pop("pending_run")))
else:
    ss.pop("pending_run", None)
    with _main.container():
        if ss.get("write_result"):
            try:
                render_result(ss.write_result)
            except LLMError as e:
                st.error(str(e))
        else:
            if ss.pop("run_cancelled", False):
                st.warning("Run stopped. Your settings are kept below: adjust and run again whenever you like.", icon="⏹")
            compose()
