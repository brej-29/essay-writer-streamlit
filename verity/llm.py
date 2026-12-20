"""Model-agnostic LLM layer.

One small interface (`LLM.complete`, `LLM.stream`, `LLM.complete_json`) over:

* any OpenAI-compatible endpoint (OpenAI, Gemini, OpenRouter, Groq, Mistral, DeepSeek,
  Together, xAI, Ollama, LM Studio, llama.cpp server, vLLM, or a custom URL);
* Anthropic's native Messages API;
* an offline deterministic demo model, so the whole app runs with no key and no GPU.

Provider quirks (models that reject ``temperature`` or want ``max_completion_tokens``)
are handled by retrying with the parameter removed, so new models work without code changes.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, Iterator, List, Optional

from verity.jsonutil import conform, extract_json
from verity.store import hosted

# --------------------------------------------------------------------------------------
# Provider presets
# --------------------------------------------------------------------------------------

PRESETS: Dict[str, Dict[str, Any]] = {
    "demo": {
        "label": "Demo (offline)", "kind": "mock", "base_url": None, "key_env": None,
        "needs_key": False, "local": True, "models": ["verity-demo"],
        "blurb": "Deterministic built-in model. No key, no GPU. Lets you explore every screen.",
    },
    "ollama": {
        "label": "Ollama", "kind": "openai", "base_url": "http://localhost:11434/v1", "key_env": None,
        "needs_key": False, "local": True, "models": ["llama3.1:8b", "qwen2.5:14b", "gemma3:12b", "mistral-small"],
        "blurb": "Local models via Ollama. Run `ollama serve` and pull a model.",
    },
    "lmstudio": {
        "label": "LM Studio", "kind": "openai", "base_url": "http://localhost:1234/v1", "key_env": None,
        "needs_key": False, "local": True, "models": [],
        "blurb": "Local models served by LM Studio's OpenAI-compatible server.",
    },
    "llamacpp": {
        "label": "llama.cpp / vLLM", "kind": "openai", "base_url": "http://localhost:8080/v1", "key_env": None,
        "needs_key": False, "local": True, "models": [],
        "blurb": "Any local OpenAI-compatible server (llama-server, vLLM, TGI, Jan...).",
    },
    "openai": {
        "label": "OpenAI", "kind": "openai", "base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY",
        "needs_key": True, "local": False, "models": ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1"],
        "blurb": "OpenAI API. Use 'Fetch models' to see what your key can access.",
    },
    "anthropic": {
        "label": "Anthropic", "kind": "anthropic", "base_url": None, "key_env": "ANTHROPIC_API_KEY",
        "needs_key": True, "local": False, "models": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"],
        "blurb": "Claude models through Anthropic's native Messages API.",
    },
    "gemini": {
        "label": "Google Gemini", "kind": "openai",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "key_env": "GEMINI_API_KEY",
        "needs_key": True, "local": False, "models": [],
        "blurb": "Gemini through Google's OpenAI-compatible endpoint.",
    },
    "openrouter": {
        "label": "OpenRouter", "kind": "openai", "base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY",
        "needs_key": True, "local": False, "models": [],
        "blurb": "Hundreds of hosted models behind one key.",
    },
    "groq": {
        "label": "Groq", "kind": "openai", "base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
        "needs_key": True, "local": False, "models": [], "blurb": "Very fast hosted open-weight models.",
    },
    "mistral": {
        "label": "Mistral", "kind": "openai", "base_url": "https://api.mistral.ai/v1", "key_env": "MISTRAL_API_KEY",
        "needs_key": True, "local": False, "models": [], "blurb": "Mistral's hosted API.",
    },
    "deepseek": {
        "label": "DeepSeek", "kind": "openai", "base_url": "https://api.deepseek.com/v1", "key_env": "DEEPSEEK_API_KEY",
        "needs_key": True, "local": False, "models": [], "blurb": "DeepSeek's hosted API.",
    },
    "together": {
        "label": "Together AI", "kind": "openai", "base_url": "https://api.together.xyz/v1", "key_env": "TOGETHER_API_KEY",
        "needs_key": True, "local": False, "models": [], "blurb": "Hosted open-weight models.",
    },
    "xai": {
        "label": "xAI", "kind": "openai", "base_url": "https://api.x.ai/v1", "key_env": "XAI_API_KEY",
        "needs_key": True, "local": False, "models": [], "blurb": "xAI's hosted API.",
    },
    "custom": {
        "label": "Custom (OpenAI-compatible)", "kind": "openai", "base_url": "http://localhost:8000/v1", "key_env": None,
        "needs_key": False, "local": False, "models": [],
        "blurb": "Any endpoint that speaks the OpenAI chat-completions protocol.",
    },
}

ROLES = {
    "writer": "Writer: plans, drafts and revises",
    "verifier": "Verifier: judges every claim against its evidence",
    "research": "Researcher: plans queries and extracts notes",
    "coach": "Coach: reviews your writing",
}


@dataclass
class ProviderConfig:
    provider: str = "demo"
    model: str = "verity-demo"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.4
    max_tokens: int = 4096
    timeout: float = 180.0

    def resolved_base_url(self) -> Optional[str]:
        return self.base_url or PRESETS.get(self.provider, {}).get("base_url")

    def resolved_key(self) -> Optional[str]:
        if self.api_key:
            return self.api_key
        if hosted():  # strangers never spend the owner's keys
            return None
        preset = PRESETS.get(self.provider, {})
        env = preset.get("key_env")
        # Never send an operator's environment key to a host the user typed in.
        if self.base_url and self.base_url.rstrip("/") != (preset.get("base_url") or "").rstrip("/"):
            return None
        return os.environ.get(env) if env else None

    def label(self) -> str:
        return f"{PRESETS.get(self.provider, {}).get('label', self.provider)} · {self.model}"

    def public_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["api_key"] = "***" if self.api_key else None
        return d


@dataclass
class CallRecord:
    purpose: str
    provider: str
    model: str
    latency_s: float
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    ok: bool = True
    error: Optional[str] = None
    served_model: Optional[str] = None  # what the endpoint says answered; routers may substitute another model


class LLMError(RuntimeError):
    pass


class EmptyResponse(LLMError):
    """The model answered without any text, e.g. a reasoning model that spent its whole token budget thinking."""


# --------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------

class LLM:
    """Uniform client. `ctx` is optional structured context used only by the demo model."""

    def __init__(self, cfg: ProviderConfig, on_call: Optional[Callable[[CallRecord], None]] = None):
        self.cfg = cfg
        self.on_call = on_call
        self.calls: List[CallRecord] = []
        self.kind = PRESETS.get(cfg.provider, PRESETS["custom"])["kind"]
        self._client = None
        self._dropped_params: set = set()

    # ---- client construction -------------------------------------------------------
    def _openai(self):
        if self._client is None:
            from openai import OpenAI
            key = self.cfg.resolved_key() or "not-needed"
            self._client = OpenAI(api_key=key, base_url=self.cfg.resolved_base_url(),
                                  timeout=self.cfg.timeout, max_retries=2)
        return self._client

    def _anthropic(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover
                raise LLMError("Install the 'anthropic' package to use Anthropic models.") from e
            self._client = anthropic.Anthropic(api_key=self.cfg.resolved_key() or "not-set", timeout=self.cfg.timeout,
                                               max_retries=2)
        return self._client

    def _record(self, rec: CallRecord) -> None:
        self.calls.append(rec)
        if self.on_call:
            try:
                self.on_call(rec)
            except Exception:
                pass

    # ---- public API ------------------------------------------------------------------
    def complete(self, system: str, user: str, *, purpose: str = "", temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None, json_mode: bool = False, ctx: Optional[dict] = None) -> str:
        return "".join(self._run(system, user, purpose=purpose, temperature=temperature,
                                 max_tokens=max_tokens, json_mode=json_mode, ctx=ctx, stream=False))

    def stream(self, system: str, user: str, *, purpose: str = "", temperature: Optional[float] = None,
               max_tokens: Optional[int] = None, ctx: Optional[dict] = None) -> Iterator[str]:
        yield from self._run(system, user, purpose=purpose, temperature=temperature,
                             max_tokens=max_tokens, json_mode=False, ctx=ctx, stream=True)

    def complete_json(self, system: str, user: str, *, purpose: str = "", default: Any = None,
                      ctx: Optional[dict] = None, temperature: Optional[float] = 0.1,
                      max_tokens: Optional[int] = None, shape: Optional[dict] = None) -> Any:
        """Ask for JSON; parse tolerantly; one repair attempt; fall back to `default`. With `shape` the result is
        always a dict whose declared keys have the declared types (see jsonutil.conform)."""
        data = self._complete_json(system, user, purpose=purpose, default=default, ctx=ctx,
                                   temperature=temperature, max_tokens=max_tokens)
        return data if shape is None else conform(data, shape)

    def _complete_json(self, system: str, user: str, *, purpose: str, default: Any, ctx: Optional[dict],
                       temperature: Optional[float], max_tokens: Optional[int]) -> Any:
        sys_json = system + "\n\nRespond with valid JSON only. No prose, no markdown fences."
        try:
            raw = self.complete(sys_json, user, purpose=purpose, json_mode=True, ctx=ctx,
                                temperature=temperature, max_tokens=max_tokens)
        except EmptyResponse:  # nothing to repair; the failed call is on record
            return default
        parsed = extract_json(raw)
        if parsed is not None:
            return parsed
        try:
            repair = self.complete(
                "You fix malformed JSON. Return only the corrected JSON value.",
                f"Fix this so it is valid JSON, keeping all content:\n\n{raw[:12000]}",
                purpose=purpose + ":repair", json_mode=True, ctx={**(ctx or {}), "repair": True},
                temperature=0.0,
            )
        except EmptyResponse:
            return default
        parsed = extract_json(repair)
        return parsed if parsed is not None else default

    def list_models(self) -> List[str]:
        if self.kind == "mock":
            return PRESETS["demo"]["models"]
        if self.kind == "anthropic":
            client = self._anthropic()
            return sorted(m.id for m in client.models.list(limit=100))
        client = self._openai()
        return sorted(m.id for m in client.models.list())

    def ping(self) -> Dict[str, Any]:
        t0 = time.time()
        try:
            out = self.complete("You are a health check.", "Reply with the single word: ready",
                                purpose="ping", max_tokens=16, temperature=0)
            return {"ok": True, "latency_s": round(time.time() - t0, 2), "reply": out.strip()[:60]}
        except EmptyResponse:  # reachable, but a reasoning model can't finish thinking in a 16-token test
            return {"ok": True, "latency_s": round(time.time() - t0, 2), "reply": "(connected, no text in this short test)"}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "latency_s": round(time.time() - t0, 2), "error": str(e)[:400]}

    # ---- dispatch --------------------------------------------------------------------
    def _run(self, system, user, *, purpose, temperature, max_tokens, json_mode, ctx, stream) -> Iterator[str]:
        temp = self.cfg.temperature if temperature is None else temperature
        mtok = max_tokens or self.cfg.max_tokens
        t0 = time.time()
        rec = CallRecord(purpose=purpose, provider=self.cfg.provider, model=self.cfg.model, latency_s=0)
        try:
            if self.kind == "mock":
                from verity.demo_model import demo_respond
                text = demo_respond(purpose, system, user, ctx or {})
                if stream:
                    for i in range(0, len(text), 24):
                        yield text[i:i + 24]
                        time.sleep(0.004)
                else:
                    yield text
                rec.output_tokens = len(text) // 4
                rec.input_tokens = (len(system) + len(user)) // 4
            elif self.kind == "anthropic":
                yield from self._anthropic_run(system, user, temp, mtok, stream, rec)
            else:
                yield from self._openai_run(system, user, temp, mtok, json_mode, stream, rec)
        except Exception as e:  # noqa: BLE001
            rec.ok, rec.error = False, str(e)[:300]
            rec.latency_s = round(time.time() - t0, 3)
            self._record(rec)
            if isinstance(e, LLMError):
                raise
            raise LLMError(f"{self.cfg.label()} failed during '{purpose}': {e}") from e
        rec.latency_s = round(time.time() - t0, 3)
        self._record(rec)

    def _openai_run(self, system, user, temp, mtok, json_mode, stream, rec) -> Iterator[str]:
        client = self._openai()
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        params: Dict[str, Any] = {"model": self.cfg.model, "messages": messages,
                                  "temperature": temp, "max_tokens": mtok}
        if json_mode:
            params["response_format"] = {"type": "json_object"}
        for p in self._dropped_params:
            params.pop(p, None)
        if "max_tokens" in self._dropped_params:
            params["max_completion_tokens"] = mtok

        empties = 0
        for _ in range(6):
            if empties == 2:
                break
            try:
                got = False
                if stream:
                    params_s = dict(params, stream=True)
                    resp = client.chat.completions.create(**params_s)
                    for chunk in resp:
                        rec.served_model = getattr(chunk, "model", None) or rec.served_model
                        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                            got = got or bool(chunk.choices[0].delta.content.strip())
                            yield chunk.choices[0].delta.content
                else:
                    resp = client.chat.completions.create(**params)
                    rec.served_model = getattr(resp, "model", None)
                    if getattr(resp, "usage", None):
                        rec.input_tokens = (rec.input_tokens or 0) + (resp.usage.prompt_tokens or 0)
                        rec.output_tokens = (rec.output_tokens or 0) + (resp.usage.completion_tokens or 0)
                    text = resp.choices[0].message.content or ""
                    got = bool(text.strip())
                    if got:
                        yield text
                if got:
                    return
                empties += 1
                key = "max_completion_tokens" if "max_completion_tokens" in params else "max_tokens"
                params[key] = mtok * 2  # one more try, with room to finish thinking
            except Exception as e:  # noqa: BLE001
                msg = str(e).lower()
                changed = False
                if "temperature" in msg and "temperature" in params:
                    params.pop("temperature"); self._dropped_params.add("temperature"); changed = True
                if "max_tokens" in msg and "max_tokens" in params:
                    params.pop("max_tokens"); params["max_completion_tokens"] = mtok
                    self._dropped_params.add("max_tokens"); changed = True
                if "response_format" in msg and "response_format" in params:
                    params.pop("response_format"); self._dropped_params.add("response_format"); changed = True
                if not changed:
                    raise
        raise EmptyResponse(f"{rec.served_model or self.cfg.model} returned no text twice during '{rec.purpose}'. "
                            "Reasoning models can use up their whole output limit before answering: raise Max tokens "
                            "or pick a non-reasoning model.")

    def _anthropic_run(self, system, user, temp, mtok, stream, rec) -> Iterator[str]:
        client = self._anthropic()
        params: Dict[str, Any] = {"model": self.cfg.model, "max_tokens": mtok, "system": system,
                                  "messages": [{"role": "user", "content": user}], "temperature": temp}
        for p in self._dropped_params:
            params.pop(p, None)
        for _ in range(3):
            try:
                if stream:
                    with client.messages.stream(**params) as s:
                        for text in s.text_stream:
                            yield text
                        final = s.get_final_message()
                        rec.input_tokens = final.usage.input_tokens
                        rec.output_tokens = final.usage.output_tokens
                    return
                msg = client.messages.create(**params)
                rec.input_tokens = msg.usage.input_tokens
                rec.output_tokens = msg.usage.output_tokens
                yield "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
                return
            except Exception as e:  # noqa: BLE001
                if "temperature" in str(e).lower() and "temperature" in params:
                    params.pop("temperature"); self._dropped_params.add("temperature")
                    continue
                raise


@dataclass
class ModelRouter:
    """Role-based routing: a different model can write, verify, research and coach.

    Using a *different* model to verify than to write avoids a model grading its own homework.
    """
    configs: Dict[str, ProviderConfig] = field(default_factory=dict)
    on_call: Optional[Callable[[CallRecord], None]] = None
    _cache: Dict[str, LLM] = field(default_factory=dict)

    def get(self, role: str) -> LLM:
        cfg = self.configs.get(role) or self.configs.get("writer") or ProviderConfig()
        key = f"{role}:{cfg.provider}:{cfg.model}:{cfg.resolved_base_url()}"
        if key not in self._cache:
            self._cache[key] = LLM(cfg, on_call=self.on_call)
        return self._cache[key]

    def all_calls(self) -> List[CallRecord]:
        out: List[CallRecord] = []
        for llm in self._cache.values():
            out.extend(llm.calls)
        return out

    def describe(self) -> Dict[str, str]:
        return {r: (self.configs.get(r) or self.configs.get("writer") or ProviderConfig()).label() for r in ROLES}
