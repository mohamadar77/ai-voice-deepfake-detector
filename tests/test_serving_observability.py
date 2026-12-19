"""Logging allowlist: nothing outside it, and nothing unsafe inside it."""

from __future__ import annotations

import asyncio
import json
import logging

import pytest

from voice_detector.serving.observability import (
    RequestContextMiddleware,
    configure_logging,
    log_event,
)


def _last(caplog: pytest.LogCaptureFixture) -> dict:
    return json.loads(caplog.records[-1].getMessage())


def test_unknown_fields_are_refused(caplog: pytest.LogCaptureFixture):
    with pytest.raises(ValueError):
        log_event("x", filename="clip.wav")
    with pytest.raises(ValueError):
        log_event("x", score=0.5)


def test_unsafe_strings_are_redacted(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.INFO, logger="voice_detector.serving")
    log_event("score_failed", error_type="Bad Type /etc/passwd", request_id="abc-123")
    record = _last(caplog)
    assert record["error_type"] == "redacted"
    assert record["request_id"] == "abc-123"


def test_non_finite_numbers_become_null(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.INFO, logger="voice_detector.serving")
    log_event("request", total_ms=float("nan"), status=200)
    record = _last(caplog)
    assert record["total_ms"] is None and record["status"] == 200


def test_event_names_must_be_identifiers():
    with pytest.raises(ValueError):
        log_event("has space")


@pytest.fixture
def _restore_logging():
    names = ("voice_detector.serving", "uvicorn", "uvicorn.error", "python_multipart")
    saved = {
        name: (logging.getLogger(name).handlers[:], logging.getLogger(name).level,
               logging.getLogger(name).propagate)
        for name in names
    }
    yield
    for name, (handlers, level, propagate) in saved.items():
        logger = logging.getLogger(name)
        logger.handlers, logger.level, logger.propagate = handlers, level, propagate


@pytest.mark.usefixtures("_restore_logging")
def test_configure_logging_silences_libraries_that_quote_request_content(
    capsys: pytest.CaptureFixture[str],
):
    configure_logging("INFO", debug_tracebacks=False)
    silenced = logging.getLogger("python_multipart")
    assert silenced.propagate is False
    assert all(isinstance(h, logging.NullHandler) for h in silenced.handlers)

    logging.getLogger("python_multipart.multipart").warning("Consuming a byte '0x53'")
    assert "0x53" not in capsys.readouterr().err


@pytest.mark.usefixtures("_restore_logging")
def test_configure_logging_strips_tracebacks(capsys: pytest.CaptureFixture[str]):
    configure_logging("INFO", debug_tracebacks=False)
    try:
        raise RuntimeError("request detail in a traceback")
    except RuntimeError:
        logging.getLogger("uvicorn.error").exception("Exception in ASGI application")
    err = capsys.readouterr().err
    assert "Exception in ASGI application" in err
    assert "request detail" not in err and "Traceback" not in err


def test_an_exception_after_the_response_started_is_reraised():
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("late")

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        pass

    middleware = RequestContextMiddleware(app, known_paths=frozenset())
    scope = {"type": "http", "method": "GET", "path": "/x", "headers": []}
    with pytest.raises(RuntimeError, match="late"):
        asyncio.run(middleware(scope, receive, send))
