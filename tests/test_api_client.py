"""API client tests against a tiny local HTTP server that imitates the OVMS OpenAI-compatible API."""
from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vinodeck.api_client import (ApiError, ChatResult, SpeedReport, SpeedSample, chat_completion, check_health,
                                  cosine_similarity, embed, generate_image, list_models, model_ready, probe_models,
                                  vector_preview, wait_for_ready)

FAKE_PNG = b"\x89PNG\r\n\x1a\nfake-image-bytes"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    ready_models = {"llm-one", "embed-one"}
    last_chat_body: dict | None = None
    last_image_body: dict | None = None

    def log_message(self, *args):  # keep pytest output quiet
        pass

    def _json(self, code: int, payload: dict):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path == "/v1/models":
            self._json(200, {"data": [{"id": "llm-one"}, {"id": "embed-one"}]})
        elif self.path.startswith("/v2/models/") and self.path.endswith("/ready"):
            name = self.path[len("/v2/models/"):-len("/ready")]
            self.send_response(200 if name in self.ready_models else 404)
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/v1/chat/completions":
            Handler.last_chat_body = body
            model = body.get("model")
            if model == "broken":
                self._json(500, {"error": {"message": "Model not loaded"}})
                return
            if model == "truncated":
                self._json(200, {"choices": []})
                return
            if not body.get("stream"):
                content = "plain answer"
                if model == "reasoner":
                    content = ""
                self._json(200, {
                    "choices": [{"message": {"role": "assistant", "content": content,
                                             "reasoning_content": "thinking" if model == "reasoner" else ""},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 2},
                })
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            chunks = [
                {"choices": [{"delta": {"reasoning_content": "Let me "}}]},
                {"choices": [{"delta": {"reasoning_content": "think."}}]},
                {"choices": [{"delta": {"content": "Hello"}}]},
                {"choices": [{"delta": {"content": ", world"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
            if model == "unicode":
                chunks = [
                    {"choices": [{"delta": {"reasoning_content": "Думаю "}}]},
                    {"choices": [{"delta": {"content": "Привет, мир — "}}]},
                    {"choices": [{"delta": {"content": "это UTF-8"}}]},
                ]
            if model == "usage-stream":
                chunks = [
                    {"choices": [{"delta": {"content": "One"}}]},
                    {"choices": [{"delta": {"content": " two"}}]},
                    {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 7}},
                ]
            try:
                for chunk in chunks:
                    self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # the cancel test closes the stream early
        elif self.path == "/v1/images/generations":
            Handler.last_image_body = body
            model = body.get("model")
            prompt = body.get("prompt")
            if model == "broken-image":
                self._json(500, {"error": {"message": "image pipeline failed"}})
                return
            if prompt == "empty":
                self._json(200, {"data": []})
                return
            if prompt == "bad-base64":
                self._json(200, {"data": [{"b64_json": "!!!not-base64!!!"}]})
                return
            if prompt == "no-field":
                self._json(200, {"data": [{}]})
                return
            n = int(body.get("n") or 1)
            encoded = base64.b64encode(FAKE_PNG).decode()
            self._json(200, {"data": [{"b64_json": encoded} for _ in range(n)]})
        elif self.path == "/v1/embeddings":
            if body.get("model") == "not-embed":
                self._json(400, {"error": {"message": "not an embedding model"}})
                return
            inputs = body["input"]
            if isinstance(inputs, str):
                inputs = [inputs]
            data = [{"index": i, "embedding": [1.0, float(i), 0.0]} for i, _ in enumerate(inputs)]
            data.reverse()  # out of order on purpose: the client must sort by index
            self._json(200, {"data": data})
        else:
            self._json(404, {"error": {"message": "not found"}})


class QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):  # expected when a test closes a stream early
        pass


@pytest.fixture(scope="module")
def server_url():
    server = QuietServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


# A port nothing listens on (bind then close immediately).
def _dead_url() -> str:
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return f"http://127.0.0.1:{port}"


class TestDiscovery:
    def test_list_models(self, server_url):
        models = list_models(server_url)
        assert [m["id"] for m in models] == ["llm-one", "embed-one"]

    def test_model_ready_and_probe(self, server_url):
        assert model_ready(server_url, "llm-one") is True
        assert model_ready(server_url, "missing") is False
        up, ready, ids = probe_models(server_url, ["llm-one", "embed-one", "missing"])
        assert up is True and ready == {"llm-one", "embed-one"} and ids == {"llm-one", "embed-one"}
        assert check_health(server_url) == (True, [{"id": "llm-one"}, {"id": "embed-one"}])

    def test_unreachable(self):
        dead = _dead_url()
        with pytest.raises(ApiError):
            list_models(dead, timeout=0.5)
        assert check_health(dead, timeout=0.5) == (False, [])
        up, ready, ids = probe_models(dead, ["x"], timeout=0.5)
        assert up is False and ready == set() and ids == set()


class TestChat:
    def test_streaming_with_reasoning(self, server_url):
        deltas, reasoning = [], []
        result = chat_completion(
            server_url, "llm-one", [{"role": "user", "content": "hi"}], stream=True,
            on_delta=deltas.append, on_reasoning=reasoning.append,
        )
        assert result.text == "Hello, world"
        assert result.reasoning == "Let me think."
        assert deltas == ["Hello", ", world"]
        assert reasoning == ["Let me ", "think."]
        assert result.finish_reason == "stop"
        assert result.cancelled is False
        assert result.elapsed >= 0
        # No usage chunk in this fake stream: tokens fall back to the number of non-empty deltas.
        assert result.completion_tokens == 0
        assert result.stream_chunks == 4 and result.effective_completion_tokens == 4
        assert result.tokens_estimated is True
        assert 0 < result.ttft <= result.elapsed

    def test_streaming_utf8_without_charset(self, server_url):
        result = chat_completion(server_url, "unicode", [{"role": "user", "content": "привет"}], stream=True)
        assert result.text == "Привет, мир — это UTF-8"
        assert result.reasoning == "Думаю "

    def test_non_streaming(self, server_url):
        result = chat_completion(server_url, "llm-one", [{"role": "user", "content": "hi"}], stream=False)
        assert result.text == "plain answer"
        assert result.prompt_tokens == 4 and result.completion_tokens == 2

    def test_reasoning_only_response(self, server_url):
        result = chat_completion(server_url, "reasoner", [{"role": "user", "content": "hi"}], stream=False)
        assert result.text == "" and result.reasoning == "thinking"

    def test_http_error(self, server_url):
        with pytest.raises(ApiError) as exc:
            chat_completion(server_url, "broken", [{"role": "user", "content": "hi"}], stream=True)
        assert "Model not loaded" in str(exc.value) and "500" in str(exc.value)

    def test_empty_choices(self, server_url):
        with pytest.raises(ApiError):
            chat_completion(server_url, "truncated", [{"role": "user", "content": "hi"}], stream=False)

    def test_cancel_before_reading(self, server_url):
        import threading

        event = threading.Event()
        event.set()
        result = chat_completion(server_url, "llm-one", [{"role": "user", "content": "hi"}],
                                 cancel_event=event)
        assert result.cancelled is True and result.text == ""

    def test_connection_error(self):
        with pytest.raises(ApiError):
            chat_completion(_dead_url(), "llm-one", [{"role": "user", "content": "hi"}], timeout=(0.5, 0.5))

    def test_speculative_decoding_extra_body(self, server_url):
        Handler.last_chat_body = None
        result = chat_completion(
            server_url, "llm-one", [{"role": "user", "content": "hi"}], stream=False,
            extra_body={"num_assistant_tokens": 7, "branching_factor": 4, "tree_depth": 2,
                        "stream": False, "model": "must-not-override", "messages": "x"},
        )
        assert result.text == "plain answer"
        body = Handler.last_chat_body
        assert body is not None
        assert body["num_assistant_tokens"] == 7 and body["branching_factor"] == 4 and body["tree_depth"] == 2
        assert body["model"] == "llm-one" and body["stream"] is False
        assert body["messages"] == [{"role": "user", "content": "hi"}]

    def test_without_extra_body_keeps_payload_clean(self, server_url):
        Handler.last_chat_body = None
        chat_completion(server_url, "llm-one", [{"role": "user", "content": "hi"}], stream=False)
        body = Handler.last_chat_body
        assert "num_assistant_tokens" not in body and "branching_factor" not in body
        assert "stream_options" not in body

    def test_stream_requests_usage_by_default(self, server_url):
        Handler.last_chat_body = None
        chat_completion(server_url, "llm-one", [{"role": "user", "content": "hi"}], stream=True)
        assert Handler.last_chat_body["stream_options"] == {"include_usage": True}
        chat_completion(server_url, "llm-one", [{"role": "user", "content": "hi"}], stream=True,
                        include_usage=False)
        assert "stream_options" not in Handler.last_chat_body

    def test_streaming_usage_chunk(self, server_url):
        result = chat_completion(server_url, "usage-stream", [{"role": "user", "content": "hi"}], stream=True)
        assert result.text == "One two"
        assert result.prompt_tokens == 5 and result.completion_tokens == 7
        assert result.effective_completion_tokens == 7 and result.tokens_estimated is False
        assert result.stream_chunks == 2
        assert 0 < result.ttft <= result.elapsed


class TestSpeedMetrics:
    def test_speed_sample_from_chat_result(self):
        result = ChatResult(prompt_tokens=5, completion_tokens=10, elapsed=2.0, ttft=0.5)
        sample = SpeedSample.from_chat_result(result)
        assert sample.estimated is False
        assert sample.tokens_per_second == pytest.approx(5.0)
        assert sample.decoding_tokens_per_second == pytest.approx(10 / 1.5)

    def test_speed_sample_estimated_and_clamped(self):
        result = ChatResult(prompt_tokens=3, elapsed=1.0, ttft=4.0, stream_chunks=6)
        sample = SpeedSample.from_chat_result(result)
        assert sample.estimated is True and sample.completion_tokens == 6
        assert sample.ttft == pytest.approx(1.0)
        assert sample.tokens_per_second == pytest.approx(6.0)
        assert sample.decoding_tokens_per_second == pytest.approx(6.0)
        zero = SpeedSample.from_chat_result(ChatResult(elapsed=0.0, completion_tokens=4))
        assert zero.tokens_per_second == 0.0 and zero.decoding_tokens_per_second == 0.0

    def test_speed_report_aggregates_runs(self):
        first = SpeedSample(prompt_tokens=5, completion_tokens=10, elapsed=2.0, ttft=0.5)
        second = SpeedSample(prompt_tokens=5, completion_tokens=6, elapsed=1.0, ttft=0.4, estimated=True)
        report = SpeedReport([first, second])
        assert report.total_tokens == 16 and report.prompt_tokens == 10
        assert report.total_elapsed == pytest.approx(3.0)
        assert report.tokens_per_second == pytest.approx(16 / 3)
        assert report.decoding_tokens_per_second == pytest.approx(16 / 2.1)
        assert report.avg_ttft == pytest.approx(0.45)
        assert report.any_estimated is True
        empty = SpeedReport()
        assert empty.tokens_per_second == 0.0 and empty.decoding_tokens_per_second == 0.0
        assert empty.avg_ttft == 0.0 and empty.any_estimated is False


class TestImageGeneration:
    def test_generate_image_sends_options_and_decodes(self, server_url):
        Handler.last_image_body = None
        result = generate_image(server_url, "flux-one", "  a red fox  ", size="768x768", n=2,
                                negative_prompt="blurry", num_inference_steps=8, guidance_scale=3.5, seed=42)
        assert result.images == [FAKE_PNG, FAKE_PNG]
        assert result.elapsed >= 0
        body = Handler.last_image_body
        assert body["model"] == "flux-one" and body["prompt"] == "a red fox"
        assert body["size"] == "768x768" and body["n"] == 2 and body["response_format"] == "b64_json"
        assert body["negative_prompt"] == "blurry"
        assert body["num_inference_steps"] == 8 and body["guidance_scale"] == 3.5 and body["rng_seed"] == 42

    def test_generate_image_defaults_keep_payload_minimal(self, server_url):
        Handler.last_image_body = None
        result = generate_image(server_url, "flux-one", "cat")
        assert result.images == [FAKE_PNG]
        body = Handler.last_image_body
        assert body["size"] == "auto" and body["n"] == 1
        for key in ("negative_prompt", "num_inference_steps", "guidance_scale", "rng_seed"):
            assert key not in body

    def test_generate_image_errors(self, server_url):
        with pytest.raises(ApiError, match="prompt"):
            generate_image(server_url, "flux-one", "   ")
        with pytest.raises(ApiError) as exc:
            generate_image(server_url, "broken-image", "cat")
        assert "500" in str(exc.value) and "image pipeline failed" in str(exc.value)
        with pytest.raises(ApiError, match="no images"):
            generate_image(server_url, "flux-one", "empty")
        with pytest.raises(ApiError, match="base64"):
            generate_image(server_url, "flux-one", "bad-base64")
        with pytest.raises(ApiError, match="b64_json"):
            generate_image(server_url, "flux-one", "no-field")


class TestEmbeddings:
    def test_embed_orders_by_index(self, server_url):
        result = embed(server_url, "embed-one", ["first", "second", "third"])
        assert len(result.vectors) == 3
        assert [v[1] for v in result.vectors] == [0.0, 1.0, 2.0]

    def test_embed_string_input(self, server_url):
        result = embed(server_url, "embed-one", "solo")
        assert result.vectors == [[1.0, 0.0, 0.0]]

    def test_embed_error(self, server_url):
        with pytest.raises(ApiError) as exc:
            embed(server_url, "not-embed", ["x"])
        assert "not an embedding model" in str(exc.value)

    def test_cosine_similarity(self):
        assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
        assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
        assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
        assert cosine_similarity([], [1]) == 0.0
        assert cosine_similarity([1, 2], [1, 2, 3]) == 0.0
        assert cosine_similarity([0, 0], [1, 1]) == 0.0

    def test_vector_preview(self):
        text = vector_preview([1.0, -0.5], count=2)
        assert text.startswith("[+") and "…" not in text
        long = vector_preview(list(range(12)), count=3)
        assert long.endswith("…]") and long.count(",") == 3


class TestWaitForReady:
    def test_ready_immediately(self, server_url):
        out = wait_for_ready(server_url, ["llm-one", "embed-one"], lambda: (True, ""), timeout=5, poll=0.05)
        assert out.ok is True and out.ready == ["llm-one", "embed-one"]

    def test_container_dies(self, server_url):
        out = wait_for_ready(server_url, ["missing"], lambda: (False, "exited with code 1"), timeout=5, poll=0.05)
        assert out.ok is False and "exited with code 1" in out.error

    def test_cancel(self, server_url):
        import threading

        event = threading.Event()
        event.set()
        out = wait_for_ready(server_url, ["missing"], lambda: (True, ""), timeout=5, cancel_event=event, poll=0.05)
        assert out.ok is False and out.cancelled is True

    def test_timeout(self, server_url):
        logs: list[tuple[str, str]] = []
        out = wait_for_ready(server_url, ["missing"], lambda: (True, ""), timeout=0.25, poll=0.05,
                             log=lambda t, l="info": logs.append((t, l)), progress_every=10)
        assert out.ok is False and "missing" in out.error
