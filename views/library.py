import time

import pandas as pd
import streamlit as st

from verity import export as X
from verity.styles import MODES
from verity.store import hosted
from verity.ui import components as C
from verity.ui.state import get_store, model_chip_html

store = get_store()
ss = st.session_state

st.html(C.page_header("Library", "Everything you've made", "Private to this visit and not kept. Download what you want to save." if hosted() else "Stored locally in SQLite on this machine.", model_chip_html()))

runs = store.list_runs()
t1, t2, t3 = st.tabs([f"📝 Pieces ({len(runs)})", "🎓 Coaching sessions", "🗣️ Voice profiles"])

with t1:
    if not runs:
        st.info("Nothing yet. Write something in the Write Studio.")
    else:
        df = pd.DataFrame([{"id": r["id"], "When": time.strftime("%Y-%m-%d %H:%M", time.localtime(r["created"])),
                            "Title": r["title"], "Mode": MODES.get(r["mode"], {}).get("label", r["mode"]),
                            "Trust": r["trust"] or 0, "Grade": r["grade"], "Words": r["words"], "Sources": r["sources"]} for r in runs])
        ev = st.dataframe(df.drop(columns=["id"]), hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                          column_config={"Trust": st.column_config.ProgressColumn("Trust", min_value=0, max_value=100, format="%.0f")})
        sel = ev.selection.rows if ev and ev.selection else []
        if sel:
            rid = df.iloc[sel[0]]["id"]
            r = store.load_run(rid)
            c1, c2, c3 = st.columns(3)
            if c1.button("📖 Open in Write Studio", type="primary", width="stretch"):
                ss.write_result = r
                st.switch_page("views/write.py")
            c2.download_button("📦 Evidence bundle", X.bundle_zip(r), f"{rid}_bundle.zip", width="stretch")
            if c3.button("🗑️ Delete", width="stretch"):
                store.delete_run(rid)
                st.rerun()

with t2:
    sessions = store.list_coach()
    if not sessions:
        st.info("No coaching sessions yet.")
    else:
        st.dataframe(pd.DataFrame([{"When": time.strftime("%Y-%m-%d %H:%M", time.localtime(s["created"])), "Profile": s["profile"],
                                    "Mode": s["mode"], "Goal": s["goal"], "Overall": s["overall"], "Words": s["metrics"].get("words"),
                                    "Reading ease": s["metrics"].get("flesch")} for s in sessions[::-1]]), hide_index=True, width="stretch")

with t3:
    profs = store.list_profiles()
    if not profs:
        st.info("Build a voice profile in Coach → Voice profile.")
    for p in profs:
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"**{p['name']}** · {p['samples']} sample(s) · {p['voice'].get('voice_summary', '')}")
            if c2.button("Delete", key=f"delp_{p['name']}"):
                store.delete_profile(p["name"])
                st.rerun()
