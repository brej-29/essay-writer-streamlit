import html
import os

import streamlit as st

from verity.llm import LLM, ROLES
from verity.research.backends import BACKENDS
from verity.store import hosted
from verity.ui import components as C
from verity.ui.state import SECRET_ENV, get_store, keys_file, model_chip_html, provider_config, providers, save_keys_file

store = get_store()
ss = st.session_state
online = hosted()
PRESETS = providers()
E = html.escape

st.html(C.page_header("Models", "Bring any model",
                      "Verity is model-agnostic. Run fully local with Ollama / LM Studio / llama.cpp, or use any cloud API. "
                      "Give each role its own model, for example a big model to write and a <b>different</b> model to judge, "
                      "so no model grades its own homework.", model_chip_html()))

st.html('<div class="v-grid">' + "".join(
    f'<div class="v-card" style="padding:14px 16px"><div style="display:flex;justify-content:space-between;align-items:center">'
    f'<b>{E(p["label"])}</b>{C.chips([("local", "green")] if p["local"] else [("cloud", "cyan")])}</div>'
    f'<p style="font-size:.82rem;margin-top:6px">{E(p["blurb"])}</p></div>' for p in PRESETS.values()) + "</div>")
st.space("small")

tabs = st.tabs([f"{['✍️', '⚖️', '🔭', '🎓'][i]} {ROLES[r].split(':')[0]}" for i, r in enumerate(ROLES)] + ["🌐 Research sources", "🔑 Keys"])

for i, role in enumerate(ROLES):
    with tabs[i]:
        st.caption(ROLES[role])
        cur = dict(ss.models.get(role) or {})
        if role != "writer":
            same = st.toggle("Same as writer", cur.get("same_as_writer", True), key=f"same_{role}")
            if same:
                ss.models[role] = {"same_as_writer": True}
                if role == "verifier":
                    st.info("Tip: pick a different model for the verifier. Cross-model judging catches errors a model "
                            "tends to make, and then excuse, in its own writing.")
                continue
            if cur.get("same_as_writer"):
                cur = dict(ss.models["writer"])
        provs = list(PRESETS)
        c1, c2 = st.columns([1, 1.4])
        with c1:
            prov = st.selectbox("Provider", provs, index=provs.index(cur.get("provider", "demo")) if cur.get("provider") in provs else 0,
                                format_func=lambda k: PRESETS[k]["label"] + (" · local" if PRESETS[k]["local"] else ""), key=f"prov_{role}")
        p = PRESETS[prov]
        fetched = ss.get(f"fetched_{role}_{prov}", [])
        options = list(dict.fromkeys(([cur.get("model")] if cur.get("provider") == prov and cur.get("model") else []) + fetched + p["models"]))
        with c2:
            model = st.selectbox("Model", options or [""], key=f"model_{role}_{prov}", accept_new_options=True,
                                 help="Pick from the list or type any model id your provider serves.")
        c3, c4, c5 = st.columns([1.4, 0.8, 0.8])
        with c3:
            base = st.text_input("Base URL", value=(cur.get("base_url") if cur.get("provider") == prov else None) or p["base_url"] or "",
                                 key=f"base_{role}_{prov}", disabled=online or p["kind"] in ("mock", "anthropic"))
        with c4:
            temp = st.slider("Temperature", 0.0, 1.5, float(cur.get("temperature", 0.4 if role != "verifier" else 0.0)), 0.05, key=f"temp_{role}")
        with c5:
            mtok = st.number_input("Max tokens", 256, 65536, int(cur.get("max_tokens", 4096)), 256, key=f"mtok_{role}")
        if p["needs_key"] or prov == "custom":
            env = p.get("key_env")
            own_url = not base or base.rstrip("/") == (p["base_url"] or "").rstrip("/")
            has_env = bool(env and not online and os.environ.get(env) and own_url)  # env keys only ever go to the provider's own URL
            # never echo a stored key back to the browser: show that one exists, accept a replacement
            hint = "•••• key set for this session" if ss.api_keys.get(prov) else "•••• found in environment" if has_env else ""
            key = st.text_input(f"API key{' (or set ' + env + ')' if env else ''}", type="password",
                                key=f"key_{role}_{prov}", placeholder=hint)
            if key:
                ss.api_keys[prov] = key
        ss.models[role] = {"provider": prov, "model": model, "base_url": base or None, "temperature": temp, "max_tokens": int(mtok)}
        b1, b2, b3 = st.columns(3)
        if b1.button("🔌 Test connection", key=f"test_{role}", width="stretch"):
            with st.spinner("Pinging…"):
                res = LLM(provider_config(role)).ping()
            if res["ok"]:
                st.success(f"Connected in {res['latency_s']}s · reply: “{res['reply']}”")
            else:
                st.error(f"Failed after {res['latency_s']}s: {res['error']}")
        if b2.button("📋 Fetch models", key=f"fetch_{role}", width="stretch"):
            try:
                ss[f"fetched_{role}_{prov}"] = LLM(provider_config(role)).list_models()
                st.rerun()
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not list models: {e}")
        if b3.button("💾 Save as default", key=f"save_{role}", type="primary", width="stretch"):
            store.set_setting("models", ss.models)
            st.toast("Saved model settings", icon="💾")

with tabs[len(ROLES)]:
    st.markdown("Scholarly sources work out of the box. Optional settings:")
    env = store.get_setting("research_env", {}) or {}
    c1, c2 = st.columns(2)
    with c1:
        email = st.text_input("Contact email for OpenAlex polite pool (optional)", value=env.get("VERITY_CONTACT_EMAIL", ""))
        searx = "" if online else st.text_input("SearXNG URL (self-hosted web search)",
                                                value=env.get("SEARXNG_URL", "http://localhost:8888"))
    with c2:
        for k in SECRET_ENV:
            have = (ss.get("research_keys") or {}).get(k) or (not online and os.environ.get(k))
            v = st.text_input(k, type="password", key=f"env_{k}", placeholder="•••• set" if have else "not set")
            if v:
                ss.setdefault("research_keys", {})[k] = v  # this session only
    if st.button("Save research settings", type="primary"):
        env = {"VERITY_CONTACT_EMAIL": email, "SEARXNG_URL": searx}
        store.set_setting("research_env", env)
        st.toast("Saved", icon="💾")
    st.html('<div class="v-grid">' + "".join(
        f'<div class="v-card" style="padding:14px 16px"><b>{E(b["label"])}</b> {C.chips([(b["group"], "gray"), ("free" if b["free"] else "key", "green" if b["free"] else "amber")])}'
        f'<p style="font-size:.82rem;margin-top:6px">{E(b["desc"])}</p></div>' for b in BACKENDS.values()) + "</div>")

with tabs[len(ROLES) + 1]:
    if online:
        st.markdown("This is the online demo. Keys you type last only for this visit, are never saved, and go only to the "
                    "provider you chose. Run Verity on your own computer to have keys remembered.")
        st.stop()
    st.markdown("API keys live in this browser session by default. You can store them on this machine in "
                f"`{E(str(keys_file()))}` (file mode 600). They are never sent anywhere except the provider you chose.")
    if st.button("Remember keys on this machine"):
        data = {f"provider:{k}": v for k, v in ss.api_keys.items() if v}
        data.update({k: v for k, v in (ss.get("research_keys") or {}).items() if k in SECRET_ENV and v})
        save_keys_file(data)
        st.toast(f"Stored {len(data)} key(s) locally", icon="🔑")
    if st.button("Forget stored keys"):
        save_keys_file({})
        st.toast("Cleared", icon="🧹")
