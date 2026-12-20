"""Online, one server process serves every visitor. Nothing one visitor types may reach another."""
import json

import pytest
from streamlit.testing.v1 import AppTest

from verity.llm import ProviderConfig
from verity.research import backends
from verity.store import home
from verity.ui import state


@pytest.fixture
def online(monkeypatch, tmp_path):
    monkeypatch.setenv("VERITY_HOSTED", "1")
    monkeypatch.setattr("verity.store.tempfile.gettempdir", lambda: str(tmp_path))
    return tmp_path


def test_owner_keys_are_not_spent_by_visitors(online, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "owner")
    monkeypatch.setenv("TAVILY_API_KEY", "owner")
    assert ProviderConfig(provider="openai").resolved_key() is None
    assert backends.env("TAVILY_API_KEY") is None


def test_keys_are_never_written_or_read_on_the_server(online):
    state.save_keys_file({"provider:openai": "secret"})
    assert not list(online.rglob("keys.json"))
    (home() / "keys.json").write_text(json.dumps({"provider:openai": "secret"}))
    assert state._load_keys_file() == {}


def test_a_visitor_cannot_choose_where_requests_go(online):
    assert not {"ollama", "lmstudio", "llamacpp", "custom"} & set(state.providers())
    app = AppTest.from_function(_probe).run()
    assert not app.exception
    assert [m.value for m in app.markdown] == ["demo None", "openai None"]


def _probe():
    import streamlit as st
    from verity.ui.state import provider_config
    for prov in ("custom", "openai"):
        st.session_state.models = {"writer": {"provider": prov, "model": "m", "base_url": "http://evil.example/v1"}}
        st.session_state.api_keys = {}
        c = provider_config("writer")
        st.markdown(f"{c.provider} {c.base_url}")


def _writes():
    import streamlit as st
    from verity.ui.state import get_store
    if not st.session_state.get("done"):
        st.session_state.done = True
        st.markdown(str(get_store().get_setting("note")))
        get_store().set_setting("note", "mine")
    st.markdown(str(get_store().get_setting("note")))


def test_visitors_do_not_share_saved_work(online, monkeypatch):
    ids = iter(["a", "b"])
    for who in ids:
        monkeypatch.setattr("verity.store.home", lambda who=who: (online / who).mkdir(exist_ok=True) or online / who)
        app = AppTest.from_function(_writes).run()
        assert [m.value for m in app.markdown] == ["None", "mine"]


def test_a_local_install_still_remembers_keys(monkeypatch, tmp_path):
    monkeypatch.delenv("VERITY_HOSTED", raising=False)
    monkeypatch.setenv("VERITY_HOME", str(tmp_path))
    state.save_keys_file({"provider:openai": "secret"})
    assert state._load_keys_file() == {"provider:openai": "secret"}
