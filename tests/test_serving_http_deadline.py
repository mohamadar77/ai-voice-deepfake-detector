"""The header deadline against a real uvicorn server on a local ephemeral port (#143).

A tiny ASGI app stands in for the service: the deadline lives in the protocol, below
the app. The deadline is uvicorn's ``timeout_keep_alive`` (2 s here), as in serving.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest
import uvicorn

from voice_detector.serving.http_deadline import HeaderDeadlineProtocol

LIMIT = 4
DEADLINE = 2  # seconds; generous, so a slow CI runner keeps a margin


async def _app(scope: dict[str, Any], receive: Any, send: Any) -> None:
    if scope["type"] != "http":
        return
    body = b""
    while True:
        message = await receive()
        body += message.get("body", b"")
        if not message.get("more_body"):
            break
    if scope["path"] == "/slow":
        await asyncio.sleep(DEADLINE + 1)
    payload = b"ok:" + str(len(body)).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-length", str(len(payload)).encode())],
        }
    )
    await send({"type": "http.response.body", "body": payload})


@pytest.fixture
def port() -> Iterator[int]:
    config = uvicorn.Config(
        _app,
        host="127.0.0.1",
        port=0,
        http=HeaderDeadlineProtocol,
        ws="none",
        lifespan="off",
        log_config=None,
        access_log=False,
        limit_concurrency=LIMIT,
        timeout_keep_alive=DEADLINE,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    started = time.monotonic()
    while not server.started:
        assert time.monotonic() - started < 5, "the server did not start"
        time.sleep(0.01)
    yield server.servers[0].sockets[0].getsockname()[1]
    server.should_exit = True
    thread.join(timeout=5)


def _connect(port: int) -> socket.socket:
    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    time.sleep(0.05)  # let the server register the connection
    return sock


def _read_response(sock: socket.socket) -> tuple[int, bytes]:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionError("closed before a response")
        data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    lines = head.split(b"\r\n")
    status = int(lines[0].split()[1])
    fields = dict(line.split(b":", 1) for line in lines[1:])
    length = int(fields[b"content-length"])
    while len(body) < length:
        body += sock.recv(4096)
    return status, body


def _health(port: int) -> int:
    with _connect(port) as sock:
        sock.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        return _read_response(sock)[0]


def _closed_by_server(sock: socket.socket, within: float) -> bool:
    sock.settimeout(within)
    try:
        return sock.recv(1) == b""
    except TimeoutError:
        return False
    except OSError:  # reset
        return True


def test_uvicorn_is_the_locked_series_this_protocol_was_reviewed_against():
    # The protocol overrides uvicorn internals; a lock refresh must re-review it.
    assert uvicorn.__version__.startswith("0.54."), uvicorn.__version__


def test_silent_connections_are_closed_so_health_recovers(port: int):
    # uvicorn counts the /health connection itself, so LIMIT - 2 others leave room.
    silent = [_connect(port) for _ in range(LIMIT - 2)]
    assert _health(port) == 200
    silent.append(_connect(port))
    assert _health(port) == 503  # LIMIT - 1 other connections fill the slots
    assert all(_closed_by_server(sock, DEADLINE + 1) for sock in silent)
    assert _health(port) == 200
    for sock in silent:
        sock.close()


def test_headers_trickled_one_byte_at_a_time_are_cut_at_the_deadline(port: int):
    request = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Slow: " + b"a" * 100
    with _connect(port) as sock:
        started = time.monotonic()
        closed = False
        for byte in request:
            try:
                sock.sendall(bytes([byte]))
            except OSError:
                closed = True
                break
            if _closed_by_server(sock, 0.2):
                closed = True
                break
        assert closed
        assert time.monotonic() - started < DEADLINE + 1


def test_a_keep_alive_connection_serves_requests_in_turn(port: int):
    with _connect(port) as sock:
        for _ in range(2):
            sock.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            assert _read_response(sock) == (200, b"ok:0")
            time.sleep(DEADLINE / 2)


def test_a_slow_body_is_not_cut_once_the_headers_are_complete(port: int):
    with _connect(port) as sock:
        sock.sendall(
            b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 6\r\n"
            b"Connection: close\r\n\r\n"
        )
        for byte in b"abcdef":
            time.sleep(DEADLINE / 3)  # twice the deadline in all
            sock.sendall(bytes([byte]))
        assert _read_response(sock) == (200, b"ok:6")


def test_a_partial_next_request_never_cuts_the_response_in_flight(port: int):
    with _connect(port) as sock:
        sock.sendall(b"GET /slow HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        time.sleep(0.2)
        sock.sendall(b"GET /x HT")  # the next request starts but its headers do not end
        sock.settimeout(2 * DEADLINE + 3)
        assert _read_response(sock) == (200, b"ok:0")
        # Then the partial request is timed from the end of that response, even while
        # it keeps trickling: each byte cancels uvicorn's own keep-alive timer.
        started = time.monotonic()
        closed = False
        for byte in b"TP/1.1\r\nHost: 127.0.0.1\r\nX-Slow: " + b"a" * 100:
            try:
                sock.sendall(bytes([byte]))
            except OSError:
                closed = True
                break
            if _closed_by_server(sock, 0.2):
                closed = True
                break
        assert closed
        assert time.monotonic() - started < DEADLINE + 1
