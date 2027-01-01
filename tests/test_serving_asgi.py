"""The API driven as a raw ASGI app (issue #89).

These tests call the app directly rather than through ``TestClient``: the test client
keeps the request body in its own objects, which would hide whether the service still
holds the upload, and it cannot report a disconnect while a request is queued.
"""

from __future__ import annotations

import asyncio
import errno
import gc
import json
import time
import tracemalloc
from collections.abc import Iterator
from typing import Any

import pytest
from serving_fakes import FakeScorer, audio_bytes, make_settings
from starlette.datastructures import UploadFile

from voice_detector.serving.app import create_app

BOUNDARY = b"voice-detector-test-boundary"


def _multipart(data: bytes) -> tuple[bytes, bytes]:
    head = (
        b"--" + BOUNDARY + b"\r\n"
        b'Content-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
        b"Content-Type: application/octet-stream\r\n\r\n"
    )
    return head, b"\r\n--" + BOUNDARY + b"--\r\n"


def _scope(path: str, length: int | None) -> dict[str, Any]:
    headers = [
        (b"host", b"testserver"),
        (b"content-type", b"multipart/form-data; boundary=" + BOUNDARY),
    ]
    if length is None:
        headers.append((b"transfer-encoding", b"chunked"))
    else:
        headers.append((b"content-length", str(length).encode()))
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }


class _Exchange:
    """Feeds body chunks, then either waits forever or reports a disconnect."""

    def __init__(self, chunks: Iterator[bytes], *, then_disconnect: bool = False) -> None:
        self._chunks = chunks
        self._pending: bytes | None = next(chunks, None)
        self._then_disconnect = then_disconnect
        self.chunks_read = 0
        self.messages: list[dict[str, Any]] = []

    async def receive(self) -> dict[str, Any]:
        if self._pending is not None:
            body, self._pending = self._pending, next(self._chunks, None)
            self.chunks_read += 1
            return {"type": "http.request", "body": body, "more_body": self._pending is not None}
        if self._then_disconnect:
            return {"type": "http.disconnect"}
        await asyncio.sleep(3600)  # still connected; ``is_disconnected`` cancels this
        raise AssertionError("unreachable")

    async def send(self, message: dict[str, Any]) -> None:
        self.messages.append(message)

    @property
    def status(self) -> int:
        return next(m["status"] for m in self.messages if m["type"] == "http.response.start")

    @property
    def headers(self) -> dict[bytes, bytes]:
        start = next(m for m in self.messages if m["type"] == "http.response.start")
        return dict(start["headers"])


def _upload_chunks(data: bytes, chunk: int = 256 * 1024) -> Iterator[bytes]:
    head, tail = _multipart(data)
    yield head
    for start in range(0, len(data), chunk):
        yield data[start : start + chunk]
    yield tail


def _call(app: Any, path: str, exchange: _Exchange, length: int | None) -> None:
    asyncio.run(app(_scope(path, length), exchange.receive, exchange.send))


def _length(data: bytes) -> int:
    head, tail = _multipart(data)
    return len(head) + len(data) + len(tail)


# --- F1: the body limit cannot be bypassed with "/predict%0A" ----------------------


def test_an_oversize_chunked_upload_to_predict_with_a_newline_is_cut_off():
    settings = make_settings()
    cap = settings.input.max_upload_bytes + settings.input.multipart_overhead_bytes
    one_mib = b"\x00" * (1 << 20)
    total_chunks = 30

    def chunks() -> Iterator[bytes]:
        yield _multipart(b"")[0]  # a valid part header, so only the size can stop it
        for _ in range(total_chunks):
            yield one_mib

    app = create_app(settings, FakeScorer(), warmup=False)
    exchange = _Exchange(chunks())
    _call(app, "/predict\n", exchange, length=None)
    assert exchange.status == 413
    # The part header, the chunks under the cap, and the one chunk that crosses it.
    assert exchange.chunks_read <= 1 + cap // len(one_mib) + 1 < total_chunks
    assert exchange.headers.get(b"connection") == b"close"


# --- F11: a client that hung up while queued is not scored -------------------------


def test_a_client_that_disconnected_while_queued_is_not_scored():
    scorer = FakeScorer()
    app = create_app(make_settings(), scorer, warmup=False)
    data = audio_bytes(2.0)
    exchange = _Exchange(_upload_chunks(data), then_disconnect=True)
    _call(app, "/predict", exchange, _length(data))
    assert exchange.status == 499
    assert scorer.calls == 0
    assert app.state.semaphore._value == 1  # the permit was released


def test_a_connected_client_is_still_scored():
    scorer = FakeScorer()
    app = create_app(make_settings(), scorer, warmup=False)
    data = audio_bytes(2.0)
    exchange = _Exchange(_upload_chunks(data))
    _call(app, "/predict", exchange, _length(data))
    assert exchange.status == 200
    assert scorer.calls == 1
    assert app.state.semaphore._value == 1


# --- F6: a failed request keeps no copy of the upload ------------------------------

_BIG = 8_000_000


def _retained_after(app: Any, scorer: FakeScorer, data: bytes) -> int:
    """Bytes still allocated after the response, with the cyclic GC switched off."""

    gc.collect()
    gc.disable()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        exchange = _Exchange(_upload_chunks(data))
        _call(app, "/predict", exchange, _length(data))
        assert exchange.status != 200
        scorer.last_waveform = None  # the fake's own record, not the service's
        # anyio's worker drops its arguments just after posting the result.
        deadline = time.monotonic() + 1.0
        retained = tracemalloc.get_traced_memory()[0] - before
        while retained > len(data) // 2 and time.monotonic() < deadline:
            time.sleep(0.01)
            retained = tracemalloc.get_traced_memory()[0] - before
        return retained
    finally:
        tracemalloc.stop()
        gc.enable()


def _flac_cut_in_half() -> bytes:
    data = audio_bytes(28.0, fmt="FLAC", subtype="PCM_24", sample_rate=48000, channels=2)
    return data[: len(data) // 2]


@pytest.mark.parametrize(
    ("scorer", "make_upload", "status"),
    [
        (FakeScorer(), lambda: b"JUNK" * 800_000, 415),
        (FakeScorer(), _flac_cut_in_half, 400),
        (FakeScorer(), lambda: audio_bytes(100.0), 422),
        (FakeScorer(raises=RuntimeError("boom")), lambda: audio_bytes(29.0, subtype="FLOAT"), 500),
    ],
    ids=["415-sniffed", "400-decoder-error", "422-header-limit", "500-stored-exception"],
)
def test_a_failed_request_does_not_keep_the_upload(
    scorer: FakeScorer, make_upload: Any, status: int
):
    data = make_upload()
    assert len(data) > 1_500_000, "the upload must be large enough to see"
    settings = make_settings(input={"max_upload_bytes": _BIG})
    app = create_app(settings, scorer, warmup=False)

    exchange = _Exchange(_upload_chunks(data))
    _call(app, "/predict", exchange, _length(data))
    assert exchange.status == status

    assert _retained_after(app, scorer, data) < len(data) // 2
    if scorer.raises is not None:
        # The scorer keeps its exception instance; the service must not leave the
        # upload's frames attached to it.
        assert scorer.raises.__traceback__ is None


# --- F9: an exception nothing mapped becomes a typed 500 --------------------------


def test_an_unmapped_exception_is_a_typed_500_with_the_usual_headers(
    caplog: pytest.LogCaptureFixture,
):
    def broken_model_info() -> Any:
        raise RuntimeError("secret detail /private/clip.wav")

    caplog.set_level("INFO", logger="voice_detector.serving")
    app = create_app(make_settings(), FakeScorer(), warmup=False)
    app.state.service.model_info = broken_model_info
    exchange = _Exchange(iter([b""]))
    scope = _scope("/model", length=None)
    scope.update(method="GET", headers=[(b"host", b"testserver")])
    asyncio.run(app(scope, exchange.receive, exchange.send))

    assert exchange.status == 500
    body = b"".join(
        m.get("body", b"") for m in exchange.messages if m["type"] == "http.response.body"
    )
    assert b'"code":"internal_error"' in body
    assert exchange.headers[b"cache-control"] == b"no-store"
    assert exchange.headers[b"x-content-type-options"] == b"nosniff"
    assert b"x-request-id" in exchange.headers
    assert exchange.headers[b"connection"] == b"close"
    assert "unhandled_error" in caplog.text and "RuntimeError" in caplog.text
    assert "secret detail" not in caplog.text and "clip.wav" not in caplog.text


def _body(exchange: _Exchange) -> bytes:
    bodies = (m for m in exchange.messages if m["type"] == "http.response.body")
    return b"".join(m.get("body", b"") for m in bodies)


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT])
@pytest.mark.parametrize("method", ["write", "seek"])
def test_a_full_temp_disk_during_an_upload_is_a_busy_503_that_closes_the_connection(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, code: int, method: str
):
    # #144: spooling happens before the scoring queue, so a full /tmp is a capacity
    # limit like a full queue, not a server fault. ``seek`` is where a buffered
    # spool flushes at the end of the part.
    async def no_space(self: Any, *args: Any) -> None:
        raise OSError(code, "No space left on device: /tmp/secret-spool")

    monkeypatch.setattr(UploadFile, method, no_space)
    caplog.set_level("INFO", logger="voice_detector.serving")
    settings = make_settings(input={"max_upload_bytes": 8_000_000})
    app = create_app(settings, FakeScorer(), warmup=False)
    data = b"\xab\xcd" * (2 * 1024 * 1024)
    exchange = _Exchange(_upload_chunks(data))
    _call(app, "/predict", exchange, _length(data))

    assert exchange.status == 503
    assert exchange.headers[b"connection"] == b"close"
    if method == "write":
        assert exchange.chunks_read < 10  # answered with most of the body still to come
    body = json.loads(_body(exchange))
    assert body["code"] == "server_busy"
    assert body["detail"] == "The service is busy; retry shortly."
    assert b"\xab\xcd" not in _body(exchange) and b"secret-spool" not in _body(exchange)
    assert "upload_spool_full" in caplog.text
    assert "unhandled_error" not in caplog.text
    assert "secret-spool" not in caplog.text and "No space" not in caplog.text


def test_another_disk_error_during_an_upload_stays_a_typed_500_that_closes_the_connection(
    monkeypatch: pytest.MonkeyPatch,
):
    async def broken_disk(self: Any, data: bytes) -> None:
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(UploadFile, "write", broken_disk)
    settings = make_settings(input={"max_upload_bytes": 8_000_000})
    app = create_app(settings, FakeScorer(), warmup=False)
    data = bytes(4 * 1024 * 1024)
    exchange = _Exchange(_upload_chunks(data))
    _call(app, "/predict", exchange, _length(data))

    assert exchange.chunks_read < 10
    assert exchange.status == 500
    assert exchange.headers[b"connection"] == b"close"
    assert json.loads(_body(exchange))["code"] == "internal_error"
