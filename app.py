"""Verity Studio — write with receipts.

Run:  streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

# Streamlit Cloud pulls new files into a running server, which keeps the old modules in memory. Drop them after an update.
version = max(f.stat().st_mtime_ns for f in (Path(__file__).parent / "verity").rglob("*.py"))
if "verity" in sys.modules and getattr(sys.modules["verity"], "version", None) != version:
    for name in [m for m in sys.modules if m.split(".")[0] == "verity"]:
        sys.modules.pop(name, None)
import verity  # noqa: E402

verity.version = version

from verity.store import hosted  # noqa: E402
from verity.ui.state import init_state  # noqa: E402
from verity.ui.theme import inject_css  # noqa: E402

st.set_page_config(page_title="Verity Studio", page_icon="🪶", layout="wide", initial_sidebar_state="collapsed")
inject_css()
init_state()

pages = [
    st.Page("views/home.py", title="Home", icon=":material/auto_awesome:", default=True),
    st.Page("views/write.py", title="Write", icon=":material/edit_note:"),
    st.Page("views/coach.py", title="Coach", icon=":material/school:"),
    st.Page("views/verify.py", title="Check citations", icon=":material/fact_check:"),
    st.Page("views/library.py", title="Library", icon=":material/library_books:"),
    st.Page("views/models.py", title="Models", icon=":material/memory:"),
    st.Page("views/proof.py", title="Why Verity", icon=":material/verified:"),
]
nav = st.navigation(pages, position="top")
nav.run()
st.html('<div class="v-foot">Verity Studio · ' + (
    "online demo · your work is private to this visit and is not kept, so download what you want to save" if hosted() else
    "runs on your machine · your drafts never leave it unless you choose a cloud model") + "</div>")
