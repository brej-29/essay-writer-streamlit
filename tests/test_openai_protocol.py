"""Exercise the real OpenAI-compatible wire protocol (what Ollama, LM Studio, vLLM, OpenRouter... speak)
against a tiny local fake server: streaming, JSON mode and parameter-quirk fallbacks."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from verity.llm import LLM, ModelRouter, ProviderConfig
from verity.pipeline import Pipeline, WriteConfig

SEEN = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": "fake-7b", "object": "model"}, {"id": "reasoner", "object": "model"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(req)
        if req["model"] == "reasoner" and ("temperature" in req or "max_tokens" in req):
            bad = "temperature" if "temperature" in req else "max_tokens"
            return self._send(400, {"error": {"message": f"Unsupported parameter: '{bad}' is not supported with this model.",
                                              "type": "invalid_request_error", "param": bad}})
        if req["model"].startswith("thinker"):  # spends its budget thinking; "thinker-ok" answers when given more room
            content = "ready" if req["model"] == "thinker-ok" and req["max_tokens"] > 100 else ""
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunk = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "swapped-in",
                         "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": "length"}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
                return
            return self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": "swapped-in",
                                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "length"}],
                                    "usage": {"prompt_tokens": 1, "completion_tokens": 100, "total_tokens": 101}})
        sys_prompt = req["messages"][0]["content"]
        if "JSON" in sys_prompt or req.get("response_format"):
            content = json.dumps({"title": "Fake title", "thesis": "Fake thesis.", "key_questions": ["q1"],
                                  "sections": [{"heading": "Introduction", "points": []}, {"heading": "Conclusion", "points": []}]})
        else:
            content = "## Section\n\nThis is a perfectly reasonable sentence of analysis. Another thoughtful sentence follows."
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(0, len(content), 10):
                chunk = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": req["model"],
                         "choices": [{"index": 0, "delta": {"content": content[i:i + 10]}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": req["model"],
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}})


@pytest.fixture(scope="module")
def base_url():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_complete_stream_json_and_models(base_url):
    llm = LLM(ProviderConfig(provider="custom", model="fake-7b", base_url=base_url))
    assert "reasonable" in llm.complete("sys", "hi")
    assert "".join(llm.stream("sys", "hi")).startswith("## Section")
    assert llm.complete_json("sys", "give json")["title"] == "Fake title"
    assert llm.list_models() == ["fake-7b", "reasoner"]
    assert llm.calls[0].input_tokens == 11


def test_param_quirk_fallback(base_url):
    SEEN.clear()
    llm = LLM(ProviderConfig(provider="custom", model="reasoner", base_url=base_url))
    out = llm.complete("sys", "hi")
    assert "reasonable" in out
    last = SEEN[-1]
    assert "temperature" not in last and "max_tokens" not in last and "max_completion_tokens" in last


def test_pipeline_runs_over_openai_protocol(base_url):
    cfg = ProviderConfig(provider="custom", model="fake-7b", base_url=base_url)
    router = ModelRouter(configs={"writer": cfg, "verifier": cfg, "research": cfg})
    res = Pipeline(WriteConfig(topic="A topic", research_depth="off", words=500), router).run_sync()
    assert res["verification"]["grade"] == "N/A"  # analysis only: nothing verifiable, so no grade is awarded
    assert res["title"] == "Fake title"
    assert any(c["purpose"] == "draft" for c in res["calls"])


def test_empty_reply_is_retried_then_reported_not_swallowed(base_url):
    from verity.llm import EmptyResponse
    ok = LLM(ProviderConfig(provider="custom", model="thinker-ok", base_url=base_url, max_tokens=100))
    assert ok.complete("s", "u") == "ready" and "".join(ok.stream("s", "u")) == "ready"
    assert ok.calls[0].ok and ok.calls[0].served_model == "swapped-in" and ok.calls[0].output_tokens == 200

    bad = LLM(ProviderConfig(provider="custom", model="thinker", base_url=base_url, max_tokens=100))
    with pytest.raises(EmptyResponse):
        bad.complete("s", "u")
    with pytest.raises(EmptyResponse):
        list(bad.stream("s", "u"))
    assert bad.complete_json("s", "u", default={"d": 1}) == {"d": 1}
    assert len(bad.calls) == 3 and not any(c.ok for c in bad.calls)  # no pointless JSON-repair call on empty text
    assert bad.ping()["ok"]
