"""OpenAI-compatible OVMS REST client used by the playground and server health checks."""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable
from urllib.parse import quote

import requests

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
    _stop_reason: str = "stop"


@dataclass
class EmbedResult:
    vectors: list[list[float]] = field(default_factory=list)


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
    """GET /v3/models; returns the list of model objects (each has at least 'id')."""
    url = base_url.rstrip("/") + "/v3/models"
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
    """KServe readiness probe used for non-generative models, which are absent from /v3/models."""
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
                    extra_body: dict | None = None) -> ChatResult:
    """Send a chat completion. Streams deltas through callbacks; raises ApiError on HTTP/transport errors.

    extra_body lets callers pass OpenVINO GenAI request options such as ``num_assistant_tokens``
    (speculative decoding) or ``branching_factor`` / ``tree_depth`` (EAGLE3 tree drafting).
    """
    url = base_url.rstrip("/") + "/v3/chat/completions"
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
    """POST /v3/embeddings and return one vector per input."""
    url = base_url.rstrip("/") + "/v3/embeddings"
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
