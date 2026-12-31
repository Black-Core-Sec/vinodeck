"""OpenAI-compatible OVMS REST client used by the playground and server health checks."""
from __future__ import annotations

import base64
import binascii
import json
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable
from urllib.parse import quote

import requests

from .config import API_PREFIX
from .i18n import tr
from .util import shorten


class ApiError(RuntimeError):
    """An error from the OVMS REST API, with a message suitable for the UI."""


@dataclass
class ChatResult:
    text: str = ""
    reasoning: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed: float = 0.0
    finish_reason: str = ""
    error: str = ""
    cancelled: bool = False
    ttft: float = 0.0            # seconds until the first generated token (reasoning or content)
    stream_chunks: int = 0       # non-empty SSE delta chunks; fallback token estimate when usage is missing
    _stop_reason: str = "stop"

    @property
    def effective_completion_tokens(self) -> int:
        """Server-reported completion tokens, or a chunk-count estimate for streams without usage."""
        return self.completion_tokens if self.completion_tokens > 0 else self.stream_chunks

    @property
    def tokens_estimated(self) -> bool:
        return self.completion_tokens <= 0 and self.stream_chunks > 0


@dataclass
class EmbedResult:
    vectors: list[list[float]] = field(default_factory=list)


@dataclass
class ImageResult:
    images: list[bytes] = field(default_factory=list)
    elapsed: float = 0.0


@dataclass
class SpeedSample:
    """One generation run measured by the speed test."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed: float = 0.0
    ttft: float = 0.0
    estimated: bool = False

    @classmethod
    def from_chat_result(cls, result: ChatResult) -> "SpeedSample":
        elapsed = max(float(result.elapsed), 0.0)
        ttft = float(result.ttft) if 0.0 < float(result.ttft) <= elapsed else elapsed
        return cls(
            prompt_tokens=int(result.prompt_tokens),
            completion_tokens=int(result.effective_completion_tokens),
            elapsed=elapsed,
            ttft=ttft,
            estimated=bool(result.tokens_estimated),
        )

    @property
    def tokens_per_second(self) -> float:
        """End-to-end generation speed including time to first token."""
        return self.completion_tokens / self.elapsed if self.elapsed > 0 else 0.0

    @property
    def decoding_tokens_per_second(self) -> float:
        """Speed while decoding after the first token arrived."""
        decode_time = self.elapsed - self.ttft
        if decode_time <= 0:
            return self.tokens_per_second
        return self.completion_tokens / decode_time


@dataclass
class SpeedReport:
    """Aggregated result of several speed test runs."""

    samples: list[SpeedSample] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(sample.completion_tokens for sample in self.samples)

    @property
    def prompt_tokens(self) -> int:
        return sum(sample.prompt_tokens for sample in self.samples)

    @property
    def total_elapsed(self) -> float:
        return sum(sample.elapsed for sample in self.samples)

    @property
    def avg_ttft(self) -> float:
        return sum(sample.ttft for sample in self.samples) / len(self.samples) if self.samples else 0.0

    @property
    def tokens_per_second(self) -> float:
        total = self.total_elapsed
        return self.total_tokens / total if total > 0 else 0.0

    @property
    def decoding_tokens_per_second(self) -> float:
        decode_time = sum(max(sample.elapsed - sample.ttft, 0.0) for sample in self.samples)
        if decode_time <= 0:
            return self.tokens_per_second
        return self.total_tokens / decode_time

    @property
    def any_estimated(self) -> bool:
        return any(sample.estimated for sample in self.samples)


def _session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False  # never route localhost API calls through an HTTP proxy
    return session


def _short(text: str, limit: int = 500) -> str:
    return shorten(text or "", limit)


def _error_from_response(response: requests.Response) -> str:
    detail = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or err.get("code") or "")
            elif err:
                detail = str(err)
            detail = detail or str(payload.get("message") or payload.get("detail") or "")
        else:
            detail = str(payload)
    except ValueError:
        detail = ""
    if not detail:
        try:
            detail = response.text
        except Exception:
            detail = ""
    detail = _short(detail, 600)
    return f"HTTP {response.status_code}" + (f" · {detail}" if detail else "")


def list_models(base_url: str, timeout: float = 5.0, api_key: str = "") -> list[dict]:
    """GET /v1/models; returns the list of model objects (each has at least 'id')."""
    url = base_url.rstrip("/") + API_PREFIX + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        with _session() as session:
            response = session.get(url, timeout=timeout, headers=headers)
    except requests.RequestException as exc:
        raise ApiError(tr("OVMS is not reachable at {url}: {error}").format(url=base_url, error=str(exc))) from exc
    if not response.ok:
        raise ApiError(_error_from_response(response))
    try:
        payload = response.json()
    except ValueError as exc:
        raise ApiError(tr("Unexpected response from OVMS (not JSON).")) from exc
    data = payload.get("data", []) if isinstance(payload, dict) else []
    return [m for m in data if isinstance(m, dict) and m.get("id")]


def model_ready(base_url: str, name: str, timeout: float = 3.0) -> bool:
    """KServe readiness probe used for non-generative models, which are absent from /v1/models."""
    url = base_url.rstrip("/") + "/v2/models/" + quote(name, safe="") + "/ready"
    try:
        with _session() as session:
            return session.get(url, timeout=timeout).status_code == 200
    except requests.RequestException:
        return False


def probe_models(base_url: str, names: list[str], timeout: float = 3.0) -> tuple[bool, set[str], set[str]]:
    """Return (rest_is_up, ready_names, exposed_v3_ids)."""
    exposed: list[dict] = []
    try:
        exposed = list_models(base_url, timeout=timeout)
    except ApiError as exc:
        if isinstance(exc.__cause__, requests.RequestException):
            return False, set(), set()
    ids = {str(m["id"]) for m in exposed}
    ready: set[str] = set()
    for name in names:
        if name in ids or model_ready(base_url, name, timeout=timeout):
            ready.add(name)
    return True, ready, ids


def check_health(base_url: str, timeout: float = 3.0) -> tuple[bool, list[dict]]:
    try:
        return True, list_models(base_url, timeout=timeout)
    except ApiError:
        return False, []


def _extract_message_text(message: dict) -> tuple[str, str]:
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    reasoning = message.get("reasoning_content") or ""
    return str(content or ""), str(reasoning)


def chat_completion(base_url: str, model: str, messages: list[dict], *, max_tokens: int = 512,
                    temperature: float = 0.7, stream: bool = True,
                    on_delta: Callable[[str], None] | None = None,
                    on_reasoning: Callable[[str], None] | None = None,
                    on_response: Callable[[requests.Response], None] | None = None,
                    cancel_event: threading.Event | None = None,
                    timeout: tuple[float, float] = (5.0, 900.0), api_key: str = "",
                    extra_body: dict | None = None, include_usage: bool = True) -> ChatResult:
    """Send a chat completion. Streams deltas through callbacks; raises ApiError on HTTP/transport errors.

    extra_body lets callers pass OpenVINO GenAI request options such as ``num_assistant_tokens``
    (speculative decoding) or ``branching_factor`` / ``tree_depth`` (EAGLE3 tree drafting).
    """
    url = base_url.rstrip("/") + API_PREFIX + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": bool(stream),
    }
    if stream and include_usage:
        # Ask OVMS for a final usage chunk so tokens/s is based on real token counts, not an estimate.
        payload["stream_options"] = {"include_usage": True}
    if extra_body:
        payload.update({k: v for k, v in extra_body.items() if k not in ("model", "messages", "stream")})
    result = ChatResult()
    started = time.monotonic()
    try:
        with _session() as session:
            response = session.post(url, json=payload, headers=headers, stream=bool(stream), timeout=timeout)
            # SSE responses have no charset in Content-Type; requests would assume ISO-8859-1 and mangle UTF-8.
            response.encoding = "utf-8"
            if on_response is not None:
                on_response(response)  # lets the caller abort a streaming request by closing it
            try:
                if cancel_event is not None and cancel_event.is_set():
                    result.cancelled = True
                    result.elapsed = time.monotonic() - started
                    return result
                if not response.ok:
                    raise ApiError(_error_from_response(response))
                content_type = (response.headers.get("Content-Type") or "").lower()
                if not stream or "text/event-stream" not in content_type:
                    data = response.json()
                    choices = data.get("choices") or []
                    if not choices:
                        raise ApiError(_short(response.text, 400) or tr("OVMS returned an empty response."))
                    choice = choices[0]
                    text, reasoning = _extract_message_text(choice.get("message") or {})
                    result.text, result.reasoning = text, reasoning
                    result.finish_reason = str(choice.get("finish_reason") or "")
                    if text and on_delta:
                        on_delta(text)
                    if reasoning and on_reasoning:
                        on_reasoning(reasoning)
                    usage = data.get("usage") or {}
                    result.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    result.completion_tokens = int(usage.get("completion_tokens") or 0)
                    result.elapsed = time.monotonic() - started
                    result.ttft = result.elapsed
                    return result
                for raw_line in response.iter_lines(decode_unicode=True):
                    if cancel_event is not None and cancel_event.is_set():
                        result.cancelled = True
                        break
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == "[DONE]":
                        break
                    try:
                        event = json.loads(chunk)
                    except ValueError:
                        continue
                    if isinstance(event, dict) and event.get("error"):
                        err = event["error"]
                        raise ApiError(_short(err.get("message") if isinstance(err, dict) else str(err), 500))
                    usage = event.get("usage") if isinstance(event, dict) else None
                    if isinstance(usage, dict):
                        result.prompt_tokens = int(usage.get("prompt_tokens") or result.prompt_tokens)
                        result.completion_tokens = int(usage.get("completion_tokens") or result.completion_tokens)
                    choices = event.get("choices") or [] if isinstance(event, dict) else []
                    if not choices:
                        continue
                    choice = choices[0] or {}
                    delta = choice.get("delta") or {}
                    text, reasoning = _extract_message_text(delta)
                    if choice.get("finish_reason"):
                        result.finish_reason = str(choice["finish_reason"])
                    if reasoning or text:
                        if not result.ttft:
                            result.ttft = time.monotonic() - started
                        result.stream_chunks += 1
                    if reasoning:
                        result.reasoning += reasoning
                        if on_reasoning:
                            on_reasoning(reasoning)
                    if text:
                        result.text += text
                        if on_delta:
                            on_delta(text)
            finally:
                response.close()
    except ApiError:
        raise
    except requests.RequestException as exc:
        if cancel_event is not None and cancel_event.is_set():
            result.cancelled = True
            result.elapsed = time.monotonic() - started
            return result
        raise ApiError(tr("Request to OVMS failed: {error}").format(error=str(exc))) from exc
    result.elapsed = time.monotonic() - started
    return result


def embed(base_url: str, model: str, inputs: str | list[str], timeout: tuple[float, float] = (5.0, 300.0),
          api_key: str = "") -> EmbedResult:
    """POST /v1/embeddings and return one vector per input."""
    url = base_url.rstrip("/") + API_PREFIX + "/embeddings"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        with _session() as session:
            response = session.post(url, json={"model": model, "input": inputs}, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        raise ApiError(tr("Request to OVMS failed: {error}").format(error=str(exc))) from exc
    if not response.ok:
        raise ApiError(_error_from_response(response))
    try:
        payload = response.json()
    except ValueError as exc:
        raise ApiError(tr("Unexpected response from OVMS (not JSON).")) from exc
    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list) or not items:
        raise ApiError(tr("OVMS returned no embeddings. Is “{model}” an embeddings model?").format(model=model))
    ordered = sorted(items, key=lambda item: item.get("index", 0) if isinstance(item, dict) else 0)
    vectors: list[list[float]] = []
    for item in ordered:
        vector = item.get("embedding") if isinstance(item, dict) else None
        if not isinstance(vector, list):
            raise ApiError(tr("Unexpected embeddings format in the OVMS response."))
        vectors.append([float(v) for v in vector])
    return EmbedResult(vectors=vectors)


def generate_image(base_url: str, model: str, prompt: str, *, size: str = "auto", n: int = 1,
                   negative_prompt: str = "", num_inference_steps: int | None = None,
                   guidance_scale: float | None = None, seed: int | None = None,
                   timeout: tuple[float, float] = (5.0, 900.0), api_key: str = "",
                   on_response: Callable[[requests.Response], None] | None = None,
                   cancel_event: threading.Event | None = None) -> ImageResult:
    """POST /v1/images/generations and return the decoded PNG/JPEG bytes from ``data[].b64_json``."""
    if not prompt.strip():
        raise ApiError(tr("Enter a prompt for image generation."))
    url = base_url.rstrip("/") + API_PREFIX + "/images/generations"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict = {
        "model": model,
        "prompt": prompt.strip(),
        "size": (size or "auto").strip(),
        "n": max(1, int(n)),
        "response_format": "b64_json",
    }
    if negative_prompt.strip():
        payload["negative_prompt"] = negative_prompt.strip()
    if num_inference_steps:
        payload["num_inference_steps"] = int(num_inference_steps)
    if guidance_scale is not None:
        payload["guidance_scale"] = float(guidance_scale)
    if seed:
        payload["rng_seed"] = int(seed)
    started = time.monotonic()
    try:
        with _session() as session:
            response = session.post(url, json=payload, headers=headers, timeout=timeout, stream=True)
            if on_response is not None:
                on_response(response)
            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise ApiError(tr("Cancelled"))
                if not response.ok:
                    raise ApiError(_error_from_response(response))
                try:
                    data = json.loads(response.content.decode("utf-8", errors="replace"))
                except ValueError as exc:
                    raise ApiError(tr("Unexpected response from OVMS (not JSON).")) from exc
            finally:
                response.close()
    except ApiError as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise ApiError(tr("Cancelled")) from exc
        raise
    except requests.RequestException as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise ApiError(tr("Cancelled")) from exc
        raise ApiError(tr("Request to OVMS failed: {error}").format(error=str(exc))) from exc
    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        raise ApiError(tr("OVMS returned no images. Is “{model}” an image generation model?").format(model=model))
    images: list[bytes] = []
    for item in items:
        raw = item.get("b64_json") if isinstance(item, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            raise ApiError(tr("OVMS returned an image without b64_json data."))
        try:
            images.append(base64.b64decode(raw, validate=True))
        except (binascii.Error, ValueError) as exc:
            raise ApiError(tr("OVMS returned an invalid base64 image.")) from exc
    return ImageResult(images=images, elapsed=time.monotonic() - started)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def vector_preview(vector: list[float], count: int = 8) -> str:
    head = ", ".join(f"{v:+.4f}" for v in vector[:count])
    return f"[{head}, …]" if len(vector) > count else f"[{head}]"


@dataclass
class WaitOutcome:
    ok: bool
    ready: list[str] = field(default_factory=list)
    error: str = ""
    cancelled: bool = False


def wait_for_ready(base_url: str, names: list[str], container_running: Callable[[], tuple[bool, str]],
                   timeout: float = 600.0, cancel_event: threading.Event | None = None,
                   log: Callable[[str, str], None] | None = None, poll: float = 1.0,
                   progress_every: float = 15.0) -> WaitOutcome:
    """Wait until every selected model is ready, the container dies, the user cancels or time runs out.

    container_running() -> (running, detail) where detail is shown when the container is gone.
    """
    log = log or (lambda *_: None)
    started = time.monotonic()
    last_report = started
    pending = list(names)
    while True:
        if cancel_event is not None and cancel_event.is_set():
            return WaitOutcome(False, cancelled=True)
        running, detail = container_running()
        if not running:
            message = tr("The container stopped before the models became ready. {detail}").format(detail=detail)
            log(message, "err")
            return WaitOutcome(False, error=message)
        rest_up, ready, _ids = probe_models(base_url, names)
        pending = [n for n in names if n not in ready]
        if rest_up and not pending:
            return WaitOutcome(True, ready=[n for n in names if n in ready])
        now = time.monotonic()
        if now - started >= timeout:
            message = tr("Models did not become ready within {minutes} min: {names}").format(
                minutes=int(timeout // 60) or 1, names=", ".join(pending))
            log(message, "err")
            return WaitOutcome(False, error=message)
        if now - last_report >= progress_every or (not rest_up and now - started >= 2.0 and last_report == started):
            waited = int(now - started)
            if pending:
                log(tr("Waiting for models ({seconds} s): {names}").format(seconds=waited, names=", ".join(pending)),
                    "warn" if rest_up else "info")
            else:
                log(tr("Waiting for the OVMS REST API on port {port}…").format(port=base_url.rsplit(":", 1)[-1]), "info")
            last_report = now
        time.sleep(max(0.05, poll))
