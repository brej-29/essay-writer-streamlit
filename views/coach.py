import html

import pandas as pd
import streamlit as st

from verity.coach import coach as CO
from verity.coach.stylometry import METRIC_INFO, metrics, target_fit
from verity.provenance import sha
from verity.research.backends import file_to_text
from verity.styles import MODES
from verity.ui import components as C
from verity.ui.state import get_router, get_store, model_chip_html

store = get_store()
ss = st.session_state
E = html.escape
FOCUS = ["Clarity", "Structure", "Argument", "Evidence", "Grammar", "Voice", "Concision", "Tone"]

st.html(C.page_header("Writing Coach", "Get better, not ghost-written",
                      "Paste your own writing. Verity measures it, annotates it with quote-anchored feedback, compares it to "
                      "the style you're aiming for, and drills you on what matters most. It never rewrites your piece for you.",
                      model_chip_html()))

# ------------------------------------------------------------------------------------- inputs
with st.container(border=True):
    c1, c2 = st.columns([1, 2])
    with c1:
        profiles = sorted({s["profile"] for s in store.list_coach()} | {p["name"] for p in store.list_profiles()} | {"me"})
        st.selectbox("Writer profile", profiles, key="coach_profile", accept_new_options=True,
                     help="Sessions are tracked per profile so you can see progress over time. Type a new name to create one.")
        st.segmented_control("I'm writing as a…", list(MODES), default="student", key="coach_mode", required=True,
                             format_func=lambda k: f"{MODES[k]['icon']} {MODES[k]['label']}")
        st.text_area("My goal", key="coach_goal", height=110,
                     placeholder="e.g. 'Get my history essays from a B to an A', 'Sound less stiff on my blog', "
                                 "'Write tighter literature reviews'")
        st.pills("Focus on", FOCUS, selection_mode="multi", key="coach_focus")
    with c2:
        up = st.file_uploader("Upload your writing (txt, md, docx, pdf)", type=["txt", "md", "docx", "pdf"], key="coach_up")
        if up is not None and ss.get("_coach_up_name") != up.name:
            ss._coach_up_name = up.name
            ss.coach_text = file_to_text(up.name, up.getvalue())
        st.text_area("Your writing", key="coach_text", height=300, placeholder="Paste a paragraph, an essay, a blog draft…")
        with st.expander("✨ Writing I want to sound like (optional)"):
            st.text_area("Paste a sample of the style you admire", key="coach_asp", height=140,
                         help="Verity measures it and shows how your style compares.")
    go = st.button("🎓 Coach me", type="primary", width="stretch", disabled=len((ss.get("coach_text") or "").split()) < 30)
    if len((ss.get("coach_text") or "").split()) < 30:
        st.caption("Paste at least ~30 words for a meaningful analysis.")

if go:
    with st.status("Your coach is reading…", expanded=False) as stt:
        stt.write("Measuring style metrics and running the linter…")
        res = CO.analyze(ss.coach_text, ss.get("coach_goal", ""), ss.coach_mode, get_router().get("coach"),
                         ss.get("coach_focus") or [], ss.get("coach_asp", ""))
        stt.write("Anchoring every comment to your exact words…")
        store.save_coach(ss.coach_profile, ss.coach_mode, ss.get("coach_goal", ""), res["overall"] or 0,
                         res["metrics"], res["feedback"], ss.coach_text)
        stt.update(label="Feedback ready", state="complete")
    ss.coach_result = res
    ss.coach_chat = []

res = ss.get("coach_result")
if not res:
    st.html('<div class="v-grid" style="margin-top:18px">' + "".join([
        C.feature_card("📏", "Measured, not guessed", "Sentence rhythm, reading ease, passive voice, hedging, filler, vocabulary range: "
                       "computed deterministically and compared to targets for your mode."),
        C.feature_card("📍", "Feedback on your exact words", "Every comment is anchored to a quote from your text. If the model "
                       "quotes something you didn't write, Verity throws the comment away."),
        C.feature_card("🏋️", "Drills + chat", "Targeted exercises for your top priorities, and a coach you can question about your piece."),
        C.feature_card("🗣️", "Your voice, saved", "Turn your samples into a voice profile and the Write Studio will draft in your style."),
    ]) + "</div>")
    st.stop()

fb = res["feedback"]
mode = MODES[res["mode"]]
_digest = sha(ss.get("coach_text", ""))[:12]
_chips = C.chips([("Human-authored text · coach never edits it", "green"), (f"sha256 {_digest}…", "gray"),
                  (f"{res['metrics']['words']} words", "gray")])
st.html(f'<div style="margin-top:8px">{_chips}</div>')
tabs = st.tabs(["🧭 Overview", "🖍️ Annotated", "🧬 Style fingerprint", "🏋️ Practice", "💬 Ask your coach", "📈 Progress", "🗣️ Voice profile"])

with tabs[0]:
    a, b = st.columns([1, 2], gap="large")
    with a:
        st.echarts_chart(C.ring(res["overall"] or 0, 10, res.get("overall_kind", "overall / 10")), height=230)
        st.html(f'<div class="v-card"><div class="v-eyebrow">How you sound</div><p style="margin-top:6px">{E(fb.get("voice_description", ""))}</p></div>')
    with b:
        st.html(f'<div class="v-card"><div class="v-eyebrow">Summary</div><p style="margin-top:6px;font-size:1.02rem">{E(fb.get("summary", ""))}</p></div>')
        st.markdown("#### Your top priorities")
        for i, p in enumerate(fb.get("priorities", [])[:3]):
            st.html(f'<div class="v-ref"><div class="badge v-grad" style="font-size:1.6rem;min-width:40px">{i + 1}</div><div class="raw">{E(p)}</div></div>')
    if fb.get("rubric"):
        st.markdown("#### Rubric")
        st.echarts_chart(C.hbar([x["name"] for x in fb["rubric"]], [x.get("score", 0) for x in fb["rubric"]]), height=60 + 38 * len(fb["rubric"]))
        for x in fb["rubric"]:
            st.caption(f"**{x['name']}** · {x.get('comment', '')}")
    if fb.get("strengths"):
        st.markdown("#### What's working")
        st.html('<div class="v-grid">' + "".join(
            f'<div class="v-card"><div class="v-icon">💚</div><p style="margin-top:8px;color:#e6e8f2"><i>“{E(s.get("quote", ""))}”</i></p>'
            f'<p style="margin-top:8px">{E(s.get("why", ""))}</p></div>' for s in fb["strengths"]) + "</div>")

with tabs[1]:
    ann = res["annotations"]
    types = sorted({a.get("type", "style") for a in ann if a.get("severity") != "good"})
    show = st.pills("Show", ["Strengths"] + types, selection_mode="multi", default=["Strengths"] + types, key="ann_filter")
    vis = [a for a in ann if (a.get("severity") == "good" and "Strengths" in show) or (a.get("severity") != "good" and a.get("type", "style") in show)]
    st.html('<div class="v-legend"><span><i style="background:#34d399"></i>Strength</span><span><i style="background:#f87171"></i>High priority</span>'
            '<span><i style="background:#fbbf24"></i>Medium</span><span><i style="background:#60a5fa"></i>Low / rule-based</span>'
            '<span class="v-muted">Hover a highlight for the explanation.</span></div>')
    st.html(C.annotated_text(ss.get("coach_text", ""), vis))
    if res.get("dropped_quotes"):
        st.caption(f"🛡️ {res['dropped_quotes']} model comment(s) were discarded because their quote was not in your text.")
    st.markdown("#### Issues in detail")
    for it in fb.get("issues", []):
        sev = {"high": "red", "medium": "amber", "low": "cyan"}.get(it.get("severity", "low"), "gray")
        with st.container(border=True):
            st.html(C.chips([(it.get("type", "").title(), "gray"), (it.get("severity", ""), sev)]) +
                    f'<div style="margin-top:8px"><i>“{E(it.get("quote", ""))}”</i></div>'
                    f'<div style="margin-top:6px">{E(it.get("explanation", ""))}</div>'
                    f'<div style="margin-top:6px;color:#a7f3d0">→ {E(it.get("suggestion", ""))}</div>')
    dr = fb.get("demo_rewrite") or {}
    if dr.get("original"):
        st.markdown("#### One worked example")
        st.html(C.diff_html(dr["original"], dr.get("rewrite", "")))
        st.caption(dr.get("what_changed", ""))

with tabs[2]:
    met, fit = res["metrics"], res["fit"]
    asp = res.get("aspiration_metrics")
    keys = list(fit)
    ind = [{"name": METRIC_INFO.get(k, (k,))[0], "max": 1} for k in keys]

    def norm(val, k):
        lo, hi = fit[k]["lo"], fit[k]["hi"]
        span = hi - lo or 1
        return round(max(0, min(1, (val - (lo - span)) / (3 * span))), 3)
    series = [{"name": "You", "value": [norm(met[k], k) for k in keys]},
              {"name": f"{mode['label']} target (mid)", "value": [norm((fit[k]["lo"] + fit[k]["hi"]) / 2, k) for k in keys], "dashed": True}]
    if asp:
        series.append({"name": "Style you admire", "value": [norm(asp.get(k, 0), k) for k in keys]})
    a, b = st.columns([1.1, 1], gap="large")
    with a:
        st.echarts_chart(C.radar(ind, series), height=430)
    with b:
        on = sum(1 for k in keys if fit[k]["status"] == "on_target")
        st.html(C.kpis([("On target", f"{on}/{len(keys)}", f"for {mode['label']}"), ("Reading ease", met["flesch"], f"grade {met['grade_level']}"),
                        ("Sentences", met["sentences"], f"avg {met['avg_sentence_len']} words")]))
        rows = []
        for k in keys:
            name, unit, why = METRIC_INFO.get(k, (k, "", ""))
            f = fit[k]
            rows.append({"Metric": name, "You": f["value"], "Target": f"{f['lo']}–{f['hi']}",
                         "Status": {"on_target": "✅ on target", "low": "⬇️ low", "high": "⬆️ high"}[f["status"]],
                         **({"Admired": asp.get(k)} if asp else {}), "Why it matters": why})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=320)
    with st.expander("All measurements"):
        st.json(met)

with tabs[3]:
    for ex in fb.get("exercises", []):
        st.html(f'<div class="v-ref"><div class="badge" style="color:#22d3ee">⏱ {ex.get("minutes", 10)} min</div><div>'
                f'<div class="raw"><b>{E(ex.get("title", ""))}</b></div><div class="m">{E(ex.get("instructions", ""))}</div></div></div>')
    if st.button("🎲 Give me a fresh drill"):
        with st.spinner("Designing a drill…"):
            ss.drill = CO.practice(res["mode"], res.get("goal", ""), fb.get("priorities", []), get_router().get("coach"))
    if ss.get("drill"):
        d = ss.drill
        st.html(f'<div class="v-card"><div class="v-eyebrow">{E(d.get("focus", "drill"))} · {d.get("minutes", 10)} min</div>'
                f'<h3>{E(d.get("title", ""))}</h3><p>{E(d.get("prompt", ""))}</p>' + C.chips([(c, "amber") for c in d.get("constraints", [])]) + "</div>")
        attempt = st.text_area("Your attempt", height=180, key="drill_attempt")
        if st.button("Check my attempt") and attempt.strip():
            m2 = metrics(attempt)
            f2 = target_fit(m2, mode["targets"])
            on2 = sum(1 for v in f2.values() if v["status"] == "on_target")
            st.html(C.kpis([("On target now", f"{on2}/{len(f2)}", f"was {sum(1 for v in fit.values() if v['status'] == 'on_target')}/{len(fit)}"),
                            ("Avg sentence", m2["avg_sentence_len"], f"was {met['avg_sentence_len']}"),
                            ("Filler / 100w", m2["filler_rate"], f"was {met['filler_rate']}"),
                            ("Passive %", m2["passive_pct"], f"was {met['passive_pct']}")]))

with tabs[4]:
    ss.setdefault("coach_chat", [])
    chat_box = st.container(height=440, border=True)
    with chat_box:
        if not ss.coach_chat:
            st.chat_message("assistant", avatar="🎓").markdown(
                "Ask me anything about your piece: *Why is my intro weak? How do I make paragraph 3 flow? Is my thesis arguable?*")
        for msg in ss.coach_chat:
            st.chat_message(msg["role"], avatar="🎓" if msg["role"] == "assistant" else "🧑").markdown(msg["content"])
    q = st.chat_input("Ask your coach…")
    if q:
        ss.coach_chat.append({"role": "user", "content": q})
        with chat_box:
            st.chat_message("user", avatar="🧑").markdown(q)
            ans = st.chat_message("assistant", avatar="🎓").write_stream(
                CO.chat(ss.coach_chat, ss.get("coach_text", ""), res, res["mode"], get_router().get("coach")))
        ss.coach_chat.append({"role": "assistant", "content": ans})

with tabs[5]:
    hist = store.list_coach(ss.coach_profile)
    if len(hist) < 2:
        st.info("Run the coach on a few pieces under the same profile to see your progress here.")
    if hist:
        df = pd.DataFrame([{"Session": i + 1, "Overall": h["overall"], "Reading ease": h["metrics"].get("flesch"),
                            "Avg sentence": h["metrics"].get("avg_sentence_len"), "Filler /100w": h["metrics"].get("filler_rate"),
                            "Passive %": h["metrics"].get("passive_pct"), "Mode": h["mode"], "Words": h["metrics"].get("words")}
                           for i, h in enumerate(hist)])
        st.echarts_chart({
            "tooltip": {"trigger": "axis"}, "legend": {"textStyle": {"color": "#c9cce0"}},
            "grid": {"left": 40, "right": 40, "top": 40, "bottom": 30},
            "xAxis": {"type": "category", "data": [f"#{i}" for i in df["Session"]], "axisLabel": {"color": "#9aa0bd"}},
            "yAxis": [{"type": "value", "max": 10, "axisLabel": {"color": "#9aa0bd"}, "splitLine": {"lineStyle": {"color": "rgba(139,92,246,.12)"}}},
                      {"type": "value", "axisLabel": {"color": "#9aa0bd"}, "splitLine": {"show": False}}],
            "series": [{"name": "Overall /10", "type": "line", "smooth": True, "data": df["Overall"].tolist(), "lineStyle": {"width": 4}},
                       {"name": "Filler /100w", "type": "bar", "yAxisIndex": 1, "data": df["Filler /100w"].tolist(), "barWidth": 12},
                       {"name": "Passive %", "type": "bar", "yAxisIndex": 1, "data": df["Passive %"].tolist(), "barWidth": 12}]}, height=330)
        st.dataframe(df, hide_index=True, width="stretch")

with tabs[6]:
    st.markdown("Build a **voice profile** from your writing. The Write Studio can then draft in your voice, and you stay "
                "in control of what it sounds like.")
    name = st.text_input("Profile name", value=ss.get("coach_profile", "me"))
    extra = st.text_area("Add more samples (optional, separate with a line of ---)", height=140)
    if st.button("🗣️ Build & save voice profile", type="primary"):
        samples = [ss.get("coach_text", "")] + [s for s in extra.split("\n---\n") if s.strip()]
        with st.spinner("Analysing your voice…"):
            vp = CO.style_profile(samples, get_router().get("coach"))
        store.save_profile(name, vp, vp.get("metrics", {}), len(samples))
        st.success(f"Saved voice profile '{name}'. Pick it under Write → Advanced → 'Write in a saved voice'.")
        ss.last_vp = vp
    vp = ss.get("last_vp") or next((p["voice"] for p in store.list_profiles() if p["name"] == name), None)
    if vp:
        st.html(f'<div class="v-card"><div class="v-eyebrow">Voice: {E(name)}</div><h3>{E(vp.get("voice_summary", ""))}</h3>'
                f'<p><b>Rhythm:</b> {E(str(vp.get("rhythm", "")))}<br><b>Vocabulary:</b> {E(str(vp.get("vocabulary", "")))}</p>'
                + C.chips([(s, "") for s in vp.get("signature_moves", [])]) + C.chips([("✓ " + s, "green") for s in vp.get("do", [])])
                + C.chips([("✗ " + s, "red") for s in vp.get("dont", [])]) + "</div>")
