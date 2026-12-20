import streamlit as st

from verity.ui import components as C
from verity.store import hosted
from verity.ui.state import get_store, model_chip_html, provider_config

store = get_store()
t = store.totals()
cfg = provider_config("writer")

st.html(model_chip_html())
st.html(C.hero(
    "Verity Studio · verified writing, on your machine",
    'Write with <span class="v-grad">receipts.</span>',
    "An essay studio that researches real sources, drafts with any model you like (local or cloud), checks every "
    "factual sentence against its evidence, fixes what fails, and keeps a tamper-evident record of who wrote what. "
    "Plus a coach that teaches you to write it yourself.",
    [("🔒 Local-first", "green"), ("🧩 Any model: Ollama · LM Studio · OpenAI · Claude · Gemini · OpenRouter", ""),
     ("📚 OpenAlex · Crossref · arXiv", "cyan"), ("🛡️ Claim-level verification", "pink"), ("🧾 Provenance hash-chain", "amber")]))

st.space("medium")
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.page_link("views/write.py", label="Start writing", icon=":material/edit_note:", width="stretch")
with c2:
    st.page_link("views/coach.py", label="Get coached", icon=":material/school:", width="stretch")
with c3:
    st.page_link("views/verify.py", label="Check a reference list", icon=":material/fact_check:", width="stretch")
with c4:
    st.page_link("views/models.py", label="Connect a model", icon=":material/memory:", width="stretch")

st.space("small")
st.html(C.kpis([
    ("Pieces written", f"{t['runs']}", "this visit only" if hosted() else "stored locally"),
    ("Avg trust score", f"{t['avg_trust']:.0f}" if t["avg_trust"] is not None else "—", "verified accuracy /100"),
    ("Claims checked", f"{t['claims_checked']:,}", "sentence-level"),
    ("Problems caught", f"{t['issues_caught']:,}", "in first drafts (demo runs plant 2 each)"),
    ("References audited", f"{t['refs_checked']:,}", f"{t['refs_flagged']:,} flagged"),
    ("Coaching sessions", f"{t['coach']}", "your progress, tracked"),
]))

st.html('<div class="v-section-title">How Verity is different</div><div class="v-muted">General chatbots generate. '
        'Verity generates <b>and then proves it</b>, or tells you exactly where it can\'t.</div>')
st.space("small")
st.html('<div class="v-grid3">' + "".join([
    C.feature_card("📚", "Real sources only", "Retrieves from 250M+ scholarly records (OpenAlex, Crossref, arXiv) plus your own PDFs. "
                   "The writer may cite only IDs from that ledger, so a citation to anything outside it is flagged as fabricated."),
    C.feature_card("🛡️", "Every claim checked", "Each sentence is matched to the passage it cites. Numbers are cross-checked; a "
                   "judge model (ideally a different one) labels it supported, partial, unsupported or contradicted."),
    C.feature_card("🔧", "Fixes, not just flags", "Failing sentences are rewritten, hedged or removed using only the evidence, then "
                   "re-verified. Stylistic polish is reverted if it lowers accuracy."),
    C.feature_card("🎚️", "Four voices", "Student, Academic, Blog/Creator and General modes change structure, citation strictness, "
                   "rubric and coaching targets. Or write in <i>your</i> voice from a saved profile."),
    C.feature_card("🎓", "A coach, not a ghostwriter", "Paste your writing: get quote-anchored feedback, a measurable style fingerprint, "
                   "drills and a chat with your coach. Progress is tracked over time."),
    C.feature_card("🧾", "Proof of authorship", "A SHA-256 hash-chained log records every AI and human change, and word-level "
                   "attribution shows exactly what you wrote. Export it with your work."),
]) + "</div>")

st.html('<div class="v-section-title">The pipeline</div>')
st.html(C.flow([
    ("🗺️", "Brief", "Thesis, audience and key questions for the chosen mode"),
    ("🔭", "Research", "OpenAlex · Crossref · arXiv · your PDFs, ranked for relevance"),
    ("📒", "Evidence ledger", "Numbered sources; quotes verified in the source text"),
    ("✍️", "Draft", "Streamed section by section; may cite ledger IDs only"),
    ("🛡️", "Verify ⇄ repair", "Every claim checked; only failing sentences are rewritten, then re-checked"),
    ("🧾", "Final", "Bibliography in your style, trust report and provenance log"),
], loop_index=4))

st.caption(f"Current writer model: {cfg.label()} · change it in Models.")
