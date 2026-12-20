"""Session + persistent settings glue for the Streamlit UI."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

import streamlit as st

from verity.llm import PRESETS, ROLES, ModelRouter, ProviderConfig
from verity.store import Store, home, hosted

SECRET_ENV = ["OPENALEX_API_KEY", "S2_API_KEY", "TAVILY_API_KEY", "BRAVE_API_KEY"]
PLAIN_ENV = ["VERITY_CONTACT_EMAIL", "SEARXNG_URL"]


@st.cache_resource
def _machine_store() -> Store:
    return Store()


def get_store() -> Store:
    """One store per computer, or one per visitor when the app is online."""
    if not hosted():
        return _machine_store()
    if "store" not in st.session_state:
        st.session_state.store = Store()
    return st.session_state.store


def keys_file() -> Path:
    return home() / "keys.json"


def _load_keys_file() -> Dict[str, str]:
    if hosted():
        return {}
    try:
        return json.loads(keys_file().read_text())
    except Exception:
        return {}


def save_keys_file(keys: Dict[str, str]) -> None:
    """Create the file owner-only from the start (no window where it has default permissions)."""
    if hosted():  # a server disk is not the visitor's machine
        return
    path = keys_file()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(keys, indent=2))
    try:
        os.chmod(path, 0o600)  # in case the file already existed with wider permissions
    except OSError:
        pass


def init_state() -> None:
    ss = st.session_state
    if "boot" in ss:
        return
    ss.boot = True
    store = get_store()
    ss.api_keys = {}
    ss.research_keys = {}  # per-session: never written to os.environ, so sessions don't share keys
    saved = _load_keys_file()
    for k, v in saved.items():
        if k.startswith("provider:"):
            ss.api_keys[k.split(":", 1)[1]] = v
        elif k in SECRET_ENV and v:
            ss.research_keys[k] = v
    # Streamlit secrets also work
    try:
        for k, v in () if hosted() else st.secrets.items():
            if isinstance(v, str) and (k.endswith("_API_KEY") or k in PLAIN_ENV):
                os.environ.setdefault(k, v)
    except Exception:
        pass
    ss.models = store.get_setting("models", None) or {
        "writer": {"provider": "demo", "model": "verity-demo", "base_url": None, "temperature": 0.5, "max_tokens": 4096},
        "verifier": {"same_as_writer": True}, "research": {"same_as_writer": True}, "coach": {"same_as_writer": True}}


def providers() -> Dict[str, Dict[str, Any]]:
    """Providers this visitor may use. Online, a local or custom address would point at the server itself."""
    return {k: p for k, p in PRESETS.items() if not hosted() or k == "demo" or not (p["local"] or k == "custom")}


def provider_config(role: str) -> ProviderConfig:
    ss = st.session_state
    m = ss.models.get(role) or {}
    if role != "writer" and (not m or m.get("same_as_writer")):
        m = ss.models["writer"]
    prov = m.get("provider", "demo")
    if prov not in providers():
        m, prov = {}, "demo"
    return ProviderConfig(provider=prov, model=m.get("model") or (PRESETS.get(prov, {}).get("models") or [""])[0],
                          api_key=ss.api_keys.get(prov), base_url=None if hosted() else m.get("base_url") or None,
                          temperature=float(m.get("temperature", 0.4)), max_tokens=int(m.get("max_tokens", 4096)))


def get_router(run_id: str = "") -> ModelRouter:
    store = get_store()
    return ModelRouter(configs={r: provider_config(r) for r in ROLES},
                       on_call=lambda rec: store.log_call(run_id or "ui", rec))


def model_chip_html() -> str:
    cfg = provider_config("writer")
    ver = provider_config("verifier")
    local = PRESETS.get(cfg.provider, {}).get("local")
    cls = "green" if local else "cyan"
    where = "local" if local else "cloud"
    extra = ""
    if (ver.provider, ver.model) != (cfg.provider, cfg.model):
        extra = f'<span class="v-chip pink">⚖️ judge: {ver.model}</span>'
    return (f'<div class="v-chips" style="justify-content:flex-end"><span class="v-chip {cls}">● {cfg.label()} · {where}</span>{extra}</div>')


def research_env() -> Dict[str, str]:
    """Settings for research backends in this session: saved non-secret settings plus this session's keys.
    The process environment (operator defaults) is consulted by the backends as a fallback."""
    env = {k: v for k, v in (get_store().get_setting("research_env", {}) or {}).items() if k in PLAIN_ENV and v
           and not (hosted() and k == "SEARXNG_URL")}
    env.update({k: v for k, v in (st.session_state.get("research_keys") or {}).items() if v})
    return env
