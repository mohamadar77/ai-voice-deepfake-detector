"""The body limiter works on the ASGI stream, before any multipart parsing."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from voice_detector.serving.limits import BodyLimitMiddleware

PATH = "/predict"
CAP = 1000


def _scope(*, method: str = "POST", path: str = PATH, length: int | None = None) -> dict[str, Any]:
    headers = [] if length is None else [(b"content-length", str(length).encode())]
    return {"type": "http", "method": method, "path": path, "headers": headers}


class _Recorder:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []

    async def __call__(self, message: dict[str, Any]) -> None:
        self.messages.append(message)

    @property
    def status(self) -> int | None:
        for m in self.messages:
            if m["type"] == "http.response.start":
                return m["status"]
        return None

    @property
    def body(self) -> dict[str, Any]:
        parts = [m.get("body", b"") for m in self.messages if m["type"] == "http.response.body"]
        raw = b"".join(parts)
        return json.loads(raw)


def _chunks(sizes: list[int]):
    queue = [
        {"type": "http.request", "body": b"x" * n, "more_body": i < len(sizes) - 1}
        for i, n in enumerate(sizes)
    ]

    async def receive() -> dict[str, Any]:
        return queue.pop(0) if queue else {"type": "http.disconnect"}

    return receive


async def _drain_app(scope: Any, receive: Any, send: Any) -> None:
    """A downstream app that reads the whole body and answers 200."""

    while True:
        message = await receive()
        if message["type"] != "http.request" or not message.get("more_body"):
            break
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"{}"})


def _run(scope: dict[str, Any], receive: Any, *, timeout: float = 5.0) -> _Recorder:
    middleware = BodyLimitMiddleware(_drain_app, max_body_bytes=CAP, upload_timeout_seconds=timeout)
    send = _Recorder()
    asyncio.run(middleware(scope, receive, send))
    return send


def test_declared_oversize_is_rejected_without_reading_the_body():
    read = {"called": False}

    async def receive() -> dict[str, Any]:
        read["called"] = True
        return {"type": "http.request", "body": b"", "more_body": False}

    send = _run(_scope(length=CAP + 1), receive)
    assert send.status == 413
    assert send.body["code"] == "payload_too_large"
    assert read["called"] is False


def test_chunked_body_without_a_length_stops_at_the_cap():
    send = _run(_scope(), _chunks([400, 400, 400]))
    assert send.status == 413


def test_a_body_exactly_at_the_cap_passes():
    send = _run(_scope(length=CAP), _chunks([500, 500]))
    assert send.status == 200


def test_every_path_and_method_is_limited():
    # The router also matches "/predict\n" (a "$" anchor matches before a trailing
    # newline), so an exact path match could be bypassed with "/predict%0A".
    for scope in (
        _scope(path="/predict\n"),
        _scope(path="/health"),
        _scope(method="GET"),
        _scope(method="PUT", path="/anything"),
    ):
        assert _run(scope, _chunks([400, 400, 400])).status == 413


def test_non_http_scopes_pass_through():
    seen: list[str] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        seen.append(scope["type"])

    middleware = BodyLimitMiddleware(app, max_body_bytes=CAP, upload_timeout_seconds=1.0)
    asyncio.run(middleware({"type": "lifespan"}, _chunks([]), _Recorder()))
    assert seen == ["lifespan"]


def _headers(send: _Recorder) -> dict[bytes, bytes]:
    for m in send.messages:
        if m["type"] == "http.response.start":
            return dict(m.get("headers", []))
    raise AssertionError("no response started")


def _chunked_scope(**kwargs: Any) -> dict[str, Any]:
    scope = _scope(**kwargs)
    scope["headers"] = [(b"transfer-encoding", b"chunked")]
    return scope


def test_rejections_close_the_connection():
    declared = _run(_scope(length=CAP + 1), _chunks([10]))
    streamed = _run(_chunked_scope(), _chunks([400, 400, 400]))

    async def stalled() -> dict[str, Any]:
        await asyncio.sleep(10)
        return {"type": "http.request", "body": b"", "more_body": False}

    timed_out = _run(_chunked_scope(), stalled, timeout=0.05)
    for send, status in ((declared, 413), (streamed, 413), (timed_out, 408)):
        assert send.status == status
        assert _headers(send).get(b"connection") == b"close"


async def _early_answer_app(scope: Any, receive: Any, send: Any) -> None:
    """Answers without reading the body, like a 503 before the form is parsed."""

    await send({"type": "http.response.start", "status": 503, "headers": []})
    await send({"type": "http.response.body", "body": b"{}"})


def _run_app(app: Any, scope: dict[str, Any], receive: Any) -> _Recorder:
    middleware = BodyLimitMiddleware(app, max_body_bytes=CAP, upload_timeout_seconds=1.0)
    send = _Recorder()
    asyncio.run(middleware(scope, receive, send))
    return send


def test_an_answer_before_the_declared_body_is_read_closes_the_connection():
    for scope in (_scope(length=500), _chunked_scope()):
        send = _run_app(_early_answer_app, scope, _chunks([500]))
        assert _headers(send).get(b"connection") == b"close"


def test_a_complete_or_absent_body_keeps_the_connection_open():
    read_all = _run(_scope(length=800), _chunks([400, 400]))
    no_body = _run_app(_early_answer_app, _scope(method="GET"), _chunks([]))
    empty = _run_app(_early_answer_app, _scope(length=0), _chunks([]))
    for send in (read_all, no_body, empty):
        assert b"connection" not in _headers(send)


def test_a_stalled_upload_times_out_with_408():
    async def stalled() -> dict[str, Any]:
        await asyncio.sleep(10)
        return {"type": "http.request", "body": b"", "more_body": False}

    send = _run(_scope(), stalled, timeout=0.05)
    assert send.status == 408
    assert send.body["code"] == "upload_timeout"
