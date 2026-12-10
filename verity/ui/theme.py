"""Global look & feel: aurora background, glass cards, gradient type, animated stepper, evidence tooltips."""
import streamlit as st

CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Fraunces:opsz,wght@9..144,500;9..144,700;9..144,800&family=JetBrains+Mono:wght@400;600&display=swap');

:root{
  --v-bg:#0a0c16; --v-panel:rgba(20,24,48,.62); --v-panel-solid:#141830; --v-border:rgba(139,92,246,.22);
  --v-text:#e6e8f2; --v-muted:#9aa0bd; --v-violet:#8b5cf6; --v-cyan:#22d3ee; --v-pink:#f472b6; --v-green:#34d399;
  --v-amber:#fbbf24; --v-red:#f87171; --v-grad:linear-gradient(120deg,#a78bfa 0%,#22d3ee 50%,#f472b6 100%);
}

/* ---------- aurora background ---------- */
.stApp{ background: var(--v-bg); }
.stApp::before{
  content:""; position:fixed; inset:-20%; z-index:0; pointer-events:none;
  background:
    radial-gradient(40% 35% at 15% 10%, rgba(139,92,246,.22), transparent 60%),
    radial-gradient(35% 30% at 85% 15%, rgba(34,211,238,.14), transparent 60%),
    radial-gradient(45% 40% at 70% 90%, rgba(244,114,182,.12), transparent 60%);
  filter: blur(10px); animation: aurora 26s ease-in-out infinite alternate;
}
@keyframes aurora{ 0%{transform:translate3d(0,0,0) scale(1)} 50%{transform:translate3d(-3%,2%,0) scale(1.05)} 100%{transform:translate3d(2%,-2%,0) scale(1.02)} }
[data-testid="stAppViewContainer"] > .main, [data-testid="stMain"]{ position:relative; z-index:1; }
[data-testid="stHeader"]{ background: rgba(10,12,22,.55); backdrop-filter: blur(14px); border-bottom:1px solid rgba(139,92,246,.12); }
.block-container{ padding-top: 4.2rem !important; max-width: 1320px; }
[data-testid="stToolbar"] [data-testid="stAppDeployButton"]{ display:none; }

/* ---------- type ---------- */
h1,h2,h3{ letter-spacing:-.02em; }
.v-grad{ background:var(--v-grad); -webkit-background-clip:text; background-clip:text; color:transparent; background-size:200% auto; animation: shine 8s linear infinite; }
@keyframes shine{ to{ background-position: 200% center; } }
.v-eyebrow{ text-transform:uppercase; letter-spacing:.18em; font-size:.72rem; font-weight:700; color:var(--v-cyan); }
.v-muted{ color:var(--v-muted); }
.v-serif{ font-family:'Fraunces',Georgia,serif; }

/* ---------- hero ---------- */
.v-hero{ position:relative; padding:56px 48px 44px; border-radius:28px; overflow:hidden;
  background: linear-gradient(160deg, rgba(30,27,75,.85), rgba(13,16,32,.9)); border:1px solid var(--v-border);
  box-shadow: 0 30px 80px -30px rgba(139,92,246,.45), inset 0 1px 0 rgba(255,255,255,.06); }
.v-hero::after{ content:""; position:absolute; right:-120px; top:-120px; width:420px; height:420px; border-radius:50%;
  background: conic-gradient(from 90deg, #8b5cf6, #22d3ee, #f472b6, #8b5cf6); filter: blur(70px); opacity:.35; animation: spin 18s linear infinite; }
@keyframes spin{ to{ transform: rotate(360deg);} }
.v-hero h1{ font-family:'Fraunces',Georgia,serif; font-size: clamp(2.4rem, 4.6vw, 4.2rem); line-height:1.02; margin:.3rem 0 1rem; font-weight:800; }
.v-hero p.lead{ font-size:1.18rem; color:#c9cce0; max-width:760px; line-height:1.6; }
.v-chips{ display:flex; flex-wrap:wrap; gap:8px; margin-top:18px; position:relative; z-index:2; }
.v-chip{ display:inline-flex; align-items:center; gap:6px; padding:6px 12px; border-radius:999px; font-size:.8rem; font-weight:600;
  background: rgba(139,92,246,.12); border:1px solid rgba(139,92,246,.3); color:#ddd6fe; }
.v-chip.cyan{ background:rgba(34,211,238,.1); border-color:rgba(34,211,238,.35); color:#a5f3fc; }
.v-chip.pink{ background:rgba(244,114,182,.1); border-color:rgba(244,114,182,.35); color:#fbcfe8; }
.v-chip.green{ background:rgba(52,211,153,.1); border-color:rgba(52,211,153,.35); color:#a7f3d0; }
.v-chip.amber{ background:rgba(251,191,36,.1); border-color:rgba(251,191,36,.35); color:#fde68a; }
.v-chip.red{ background:rgba(248,113,113,.12); border-color:rgba(248,113,113,.4); color:#fecaca; }
.v-chip.gray{ background:rgba(148,163,184,.1); border-color:rgba(148,163,184,.3); color:#cbd5e1; }

/* ---------- cards ---------- */
.v-card{ background:var(--v-panel); border:1px solid var(--v-border); border-radius:20px; padding:22px 22px;
  backdrop-filter: blur(14px); box-shadow: 0 12px 40px -20px rgba(0,0,0,.6); transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease; height:100%; }
.v-card:hover{ transform: translateY(-3px); border-color: rgba(139,92,246,.5); box-shadow: 0 20px 50px -20px rgba(139,92,246,.35); }
.v-card h3{ margin:.2rem 0 .4rem; font-size:1.15rem; }
.v-card p{ color:#b8bcd6; font-size:.93rem; line-height:1.55; margin:0; }
.v-icon{ width:44px; height:44px; border-radius:14px; display:grid; place-items:center; font-size:1.35rem;
  background: linear-gradient(135deg, rgba(139,92,246,.35), rgba(34,211,238,.25)); border:1px solid rgba(255,255,255,.08); }
.v-grid{ display:grid; gap:16px; grid-template-columns: repeat(auto-fit, minmax(240px,1fr)); }
.v-grid3{ display:grid; gap:16px; grid-template-columns: repeat(3, minmax(0,1fr)); }
@media (max-width: 1100px){ .v-grid3{ grid-template-columns: repeat(2, minmax(0,1fr)); } }
@media (max-width: 640px){ .v-grid3{ grid-template-columns: 1fr; } }
/* page links as clickable cards */
[data-testid="stPageLink"] a{ background: linear-gradient(180deg, rgba(139,92,246,.16), rgba(34,211,238,.06));
  border:1px solid rgba(139,92,246,.35); border-radius:14px; padding:14px 16px !important; transition: all .18s ease; }
[data-testid="stPageLink"] a:hover{ border-color:#22d3ee; transform: translateY(-2px); box-shadow: 0 12px 28px -14px rgba(34,211,238,.6); }
[data-testid="stPageLink"] a p{ font-weight:600; font-size:.98rem; }
/* pipeline flow */
.v-flow{ display:flex; flex-wrap:wrap; align-items:stretch; gap:10px; }
.v-flow .st{ flex:1 1 150px; background:#0f1328; border:1px solid var(--v-border); border-radius:14px; padding:12px 14px; position:relative; }
.v-flow .st b{ display:block; color:#e6e8f2; font-size:.95rem; margin:4px 0 2px; }
.v-flow .st span{ color:#9aa0bd; font-size:.8rem; line-height:1.35; display:block; }
.v-flow .st .n{ font-size:.7rem; letter-spacing:.12em; color:#22d3ee; font-weight:700; }
.v-flow .st.loop{ border-color:rgba(251,191,36,.55); background:linear-gradient(180deg, rgba(251,191,36,.10), #0f1328); }
.v-flow .ar{ align-self:center; color:#6b7094; font-size:1.2rem; }
@media (max-width: 900px){ .v-flow .ar{ display:none; } }
.v-section-title{ font-family:'Fraunces',Georgia,serif; font-size:1.9rem; font-weight:700; margin: 2.2rem 0 .4rem; }

/* ---------- KPI tiles ---------- */
.v-kpis{ display:grid; gap:14px; grid-template-columns: repeat(auto-fit, minmax(150px,1fr)); }
.v-kpi{ background:var(--v-panel); border:1px solid var(--v-border); border-radius:18px; padding:16px 18px; position:relative; overflow:hidden; }
.v-kpi::before{ content:""; position:absolute; inset:0 0 auto 0; height:3px; background:var(--v-grad); }
.v-kpi .k{ font-size:.75rem; text-transform:uppercase; letter-spacing:.12em; color:var(--v-muted); font-weight:700; }
.v-kpi .v{ font-size:1.9rem; font-weight:800; margin-top:4px; font-variant-numeric: tabular-nums; }
.v-kpi .s{ font-size:.8rem; color:var(--v-muted); }

/* ---------- stepper ---------- */
.v-stepper{ display:flex; align-items:center; gap:0; padding:16px 18px; border-radius:18px; background:var(--v-panel); border:1px solid var(--v-border); overflow-x:auto; }
.v-step{ display:flex; flex-direction:column; align-items:center; min-width:84px; position:relative; flex:1; }
.v-step .dot{ width:36px; height:36px; border-radius:50%; display:grid; place-items:center; font-size:.95rem; font-weight:800;
  background:#1b2042; border:2px solid #2c3260; color:#7b82a8; z-index:2; transition: all .3s ease; }
.v-step .lbl{ font-size:.74rem; margin-top:6px; color:#7b82a8; font-weight:600; letter-spacing:.04em; }
.v-step .t{ font-size:.66rem; color:#5f6690; }
.v-step:not(:last-child)::after{ content:""; position:absolute; top:18px; left:calc(50% + 20px); right:calc(-50% + 20px); height:2px; background:#2c3260; z-index:1; }
.v-step.done .dot{ background:linear-gradient(135deg,#8b5cf6,#22d3ee); border-color:transparent; color:white; box-shadow:0 0 18px rgba(139,92,246,.6); }
.v-step.done .lbl{ color:#e6e8f2; }
.v-step.done:not(:last-child)::after{ background:linear-gradient(90deg,#8b5cf6,#22d3ee); }
.v-step.active .dot{ border-color:#22d3ee; color:#22d3ee; animation: pulse 1.3s ease-in-out infinite; }
.v-step.active .lbl{ color:#22d3ee; }
.v-step.skipped .dot{ opacity:.45; }
@keyframes pulse{ 0%,100%{ box-shadow:0 0 0 0 rgba(34,211,238,.55);} 50%{ box-shadow:0 0 0 10px rgba(34,211,238,0);} }

/* ---------- activity feed ---------- */
.v-feed{ font-size:.86rem; line-height:1.45; max-height:420px; overflow-y:auto; }
.v-feed .row{ display:flex; gap:10px; padding:7px 4px; border-bottom:1px dashed rgba(139,92,246,.12); animation: fadein .4s ease; }
.v-feed .ic{ width:22px; text-align:center; }
.v-feed .tx{ color:#c9cce0; }
.v-feed .tm{ margin-left:auto; color:#5f6690; font-size:.72rem; white-space:nowrap; }
@keyframes fadein{ from{opacity:0; transform: translateY(4px);} to{opacity:1; transform:none;} }

/* ---------- essay + claim highlights ---------- */
.v-paper{ background: linear-gradient(180deg, rgba(250,248,255,.98), rgba(243,241,252,.98)); color:#1e1b2e; border-radius:22px;
  padding:56px 64px; font-family:'Fraunces',Georgia,serif; font-size:1.08rem; line-height:1.85; box-shadow: 0 40px 90px -40px rgba(139,92,246,.6); }
.v-paper h1{ font-size:2.25rem; line-height:1.15; color:#1e1b2e; margin-top:0; font-weight:800; }
.v-paper h2{ font-size:1.4rem; color:#2e1065; margin-top:2rem; font-weight:700; }
.v-paper p{ margin: 0 0 1.05rem; }
.v-paper a{ color:#6d28d9; }
.v-paper .refs p{ font-size:.92rem; line-height:1.6; padding-left:1.6em; text-indent:-1.6em; }
.claim{ position:relative; border-radius:4px; padding:1px 2px; cursor:help; transition: background .2s ease; }
.claim.supported{ background: rgba(52,211,153,.16); box-shadow: inset 0 -2px 0 #10b981; }
.claim.partial{ background: rgba(251,191,36,.22); box-shadow: inset 0 -2px 0 #d97706; }
.claim.unsupported, .claim.contradicted, .claim.fabricated_citation{ background: rgba(248,113,113,.22); box-shadow: inset 0 -2px 0 #dc2626; }
.claim.needs_citation{ background: rgba(251,146,60,.2); box-shadow: inset 0 -2px 0 #ea580c; }
.claim:hover{ filter: brightness(.95); }
.claim .tip{ visibility:hidden; opacity:0; position:absolute; left:0; bottom:calc(100% + 10px); width:min(460px, 80vw); z-index:50;
  background:#0f1226; color:#e6e8f2; border:1px solid rgba(139,92,246,.45); border-radius:14px; padding:14px 16px;
  font-family: Inter, system-ui, sans-serif; font-size:.82rem; line-height:1.5; box-shadow:0 20px 50px rgba(0,0,0,.5);
  transition: opacity .18s ease, transform .18s ease; transform: translateY(6px); }
.claim:hover .tip{ visibility:visible; opacity:1; transform:none; }
.tip .q, .tip .src{ display:block; }
.tip .st{ font-weight:800; font-size:.72rem; letter-spacing:.1em; text-transform:uppercase; }
.tip .q{ margin-top:8px; padding:8px 10px; border-left:3px solid #8b5cf6; background:rgba(139,92,246,.1); border-radius:6px; color:#d4d6ea; font-style:italic; }
.tip .src{ margin-top:6px; color:#9aa0bd; font-size:.75rem; }
.cite{ font-family: Inter, sans-serif; font-size:.72em; font-weight:700; color:#6d28d9; background:#ede9fe; padding:1px 6px; border-radius:6px; margin-left:2px; vertical-align: 1px; }
.v-legend{ display:flex; flex-wrap:wrap; gap:14px; font-size:.8rem; color:#c9cce0; margin:6px 0 14px; }
.v-legend span{ display:inline-flex; align-items:center; gap:6px; }
.v-legend i{ width:14px; height:14px; border-radius:4px; display:inline-block; }

/* ---------- coach annotations ---------- */
.v-annot{ background:#0f1328; border:1px solid var(--v-border); border-radius:18px; padding:26px 30px; line-height:1.9; font-size:1.02rem; white-space:pre-wrap; }
.an{ position:relative; border-radius:4px; padding:1px 1px; cursor:help; }
.an.good{ background:rgba(52,211,153,.18); box-shadow: inset 0 -2px 0 #34d399; }
.an.high{ background:rgba(248,113,113,.2); box-shadow: inset 0 -2px 0 #f87171; }
.an.medium{ background:rgba(251,191,36,.18); box-shadow: inset 0 -2px 0 #fbbf24; }
.an.low{ background:rgba(96,165,250,.16); box-shadow: inset 0 -2px 0 #60a5fa; }
.an .tip{ visibility:hidden; opacity:0; position:absolute; left:0; bottom:calc(100% + 8px); width:min(420px,80vw); z-index:50; white-space:normal;
  background:#0a0d1d; border:1px solid rgba(139,92,246,.45); border-radius:12px; padding:12px 14px; font-size:.82rem; line-height:1.5; box-shadow:0 18px 40px rgba(0,0,0,.55); transition: opacity .15s; }
.an:hover .tip{ visibility:visible; opacity:1; }

/* ---------- source cards ---------- */
.v-src{ background:var(--v-panel); border:1px solid var(--v-border); border-radius:18px; padding:16px 18px; height:100%; position:relative; overflow:hidden; }
.v-src .sid{ position:absolute; top:14px; right:16px; font-weight:800; font-size:.8rem; color:#a78bfa; background:rgba(139,92,246,.14); padding:3px 9px; border-radius:999px; }
.v-src h4{ margin:0 40px 6px 0; font-size:.98rem; line-height:1.35; }
.v-src .meta{ font-size:.8rem; color:var(--v-muted); margin-bottom:8px; }
.v-bar{ height:6px; border-radius:99px; background:#232846; overflow:hidden; margin:8px 0 4px; }
.v-bar > div{ height:100%; border-radius:99px; background: linear-gradient(90deg,#8b5cf6,#22d3ee); }
.v-src .quote{ font-size:.8rem; color:#c9cce0; border-left:2px solid #22d3ee; padding-left:8px; margin-top:8px; font-style:italic; }

/* ---------- reference check ---------- */
.v-ref{ display:flex; gap:14px; padding:14px 16px; border-radius:16px; background:var(--v-panel); border:1px solid var(--v-border); margin-bottom:10px; animation: fadein .35s ease; }
.v-ref .badge{ min-width:150px; font-weight:800; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; }
.v-ref .raw{ font-size:.9rem; color:#e6e8f2; }
.v-ref .m{ font-size:.8rem; color:var(--v-muted); margin-top:6px; }

/* ---------- authorship ---------- */
.v-auth{ line-height:1.9; font-size:.95rem; background:#0f1328; border:1px solid var(--v-border); border-radius:16px; padding:18px 22px; }
.v-auth .ai{ background:rgba(139,92,246,.18); border-radius:3px; }
.v-auth .human{ background:rgba(52,211,153,.22); border-radius:3px; }
.v-meter{ height:14px; border-radius:99px; overflow:hidden; display:flex; background:#232846; }
.v-meter .h{ background:linear-gradient(90deg,#34d399,#22d3ee); } .v-meter .a{ background:linear-gradient(90deg,#8b5cf6,#a78bfa); }

/* ---------- diff ---------- */
.v-diff{ background:#0f1328; border:1px solid var(--v-border); border-radius:16px; padding:20px 24px; line-height:1.85; font-size:.95rem; }
.v-diff ins{ background:rgba(52,211,153,.22); text-decoration:none; border-radius:3px; }
.v-diff del{ background:rgba(248,113,113,.22); color:#fca5a5; border-radius:3px; }
.v-diff p, .v-auth p{ margin:0 0 .9em; }
.v-diff p.same{ color:#8a90b0; }
.v-diff p.chg{ border-left:3px solid #fbbf24; padding-left:12px; margin-left:-15px; }
.v-diff p.add{ border-left:3px solid #34d399; padding-left:12px; margin-left:-15px; }
.v-diff p.rm{ border-left:3px solid #f87171; padding-left:12px; margin-left:-15px; }
.v-h{ font-family:'Fraunces',serif; font-weight:700; color:#e6e8f2; margin:1.1em 0 .45em; }
.v-h1{ font-size:1.45rem; } .v-h2{ font-size:1.18rem; } .v-h3{ font-size:1.02rem; }
.v-skip{ color:#6b7094; font-size:.8rem; text-align:center; border:1px dashed var(--v-border); border-radius:10px; padding:4px; margin:.4em 0 .9em; }

/* ---------- comparison table ---------- */
.v-table{ width:100%; border-collapse:separate; border-spacing:0; overflow:hidden; border-radius:18px; border:1px solid var(--v-border); font-size:.88rem; }
.v-table th, .v-table td{ padding:12px 14px; border-bottom:1px solid rgba(139,92,246,.12); text-align:center; }
.v-table th{ background:#161a36; font-weight:700; color:#c9cce0; }
.v-table td:first-child, .v-table th:first-child{ text-align:left; }
.v-table tr td.us{ background: rgba(139,92,246,.12); }
.v-table th.us{ background: linear-gradient(135deg, rgba(139,92,246,.55), rgba(34,211,238,.35)); color:white; }
.y{ color:#34d399; font-weight:800; } .n{ color:#f87171; font-weight:800; } .p{ color:#fbbf24; font-weight:800; }

/* ---------- widgets ---------- */
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"]{
  background: linear-gradient(120deg,#7c3aed,#2563eb 55%,#0891b2); border:0; font-weight:700; letter-spacing:.01em;
  box-shadow: 0 10px 30px -10px rgba(124,58,237,.8); transition: transform .15s ease, box-shadow .2s ease; }
.stButton > button[kind="primary"]:disabled, .stButton > button[kind="primary"][disabled]{
  background: rgba(139,92,246,.14) !important; color: #6b7094 !important; box-shadow: none !important;
  border: 1px dashed rgba(139,92,246,.35) !important; cursor: not-allowed; transform: none !important; }
[data-testid="stButtonGroup"] > div{ flex-wrap: wrap !important; row-gap: 6px; }
.stButton > button[kind="primary"]:hover{ transform: translateY(-1px); box-shadow: 0 16px 36px -10px rgba(124,58,237,.95); }
[data-testid="stTabs"] button[role="tab"]{ font-weight:600; }
[data-testid="stTextArea"] textarea{ font-size:1rem; line-height:1.6; }
[data-testid="stExpander"]{ background: rgba(20,24,48,.45); border-radius:16px; }
div[data-testid="stVerticalBlockBorderWrapper"]{ border-radius:20px; }
.v-foot{ text-align:center; color:#5f6690; font-size:.8rem; margin:3rem 0 1rem; }
</style>
"""


def inject_css() -> None:
    st.html(CSS)
