"""Close connections that do not finish their request headers in time (#143).

uvicorn 0.54 arms its keep-alive timer only after a response, and any byte cancels it,
so a connection that never sends a request (or trickles its headers) holds one of the
``server.limit_concurrency`` slots until the client closes it. Enough of them make every
request, ``/health`` included, a 503. uvicorn has no setting for this.

``HeaderDeadlineProtocol`` is uvicorn's httptools protocol with one timer added: while
no request is being handled, the connection has ``server.timeout_keep_alive_seconds``
to start a request and the same again, from its first byte, to complete the request
headers, or it is closed. The timer stops at headers
complete, so a slow upload body is left to the body limiter's own deadline, and it never
runs while a request is in flight, so a response is never cut. Nothing about the
connection or its bytes is logged.

This subclasses uvicorn internals (the parser callbacks, ``cycle``, ``transport`` and
``loop``). ``tests/test_serving_http_deadline.py`` runs it against a real server and
fails when uvicorn leaves the locked 0.54 series, so a lock refresh forces a review.
"""

from __future__ import annotations

import asyncio

from uvicorn.protocols.http.httptools_impl import HttpToolsProtocol


class HeaderDeadlineProtocol(HttpToolsProtocol):
    """uvicorn's httptools protocol with a deadline for complete request headers."""

    _header_deadline: asyncio.TimerHandle | None = None

    def connection_made(self, transport: asyncio.Transport) -> None:  # type: ignore[override]
        super().connection_made(transport)
        self._arm_header_deadline()

    def connection_lost(self, exc: Exception | None) -> None:
        self._disarm_header_deadline()
        super().connection_lost(exc)

    def on_message_begin(self) -> None:
        super().on_message_begin()
        # The first byte of a request restarts the deadline, on purpose: a keep-alive
        # client that sends just before the idle deadline still gets the full time for
        # its headers. So a connection lasts at most two deadlines without complete
        # headers (idle, then headers). A pipelined request that starts while another is
        # being handled is not timed: reading pauses for it once its headers are in.
        if self._idle():
            self._arm_header_deadline()

    def on_headers_complete(self) -> None:
        self._disarm_header_deadline()
        super().on_headers_complete()

    def on_response_complete(self) -> None:
        super().on_response_complete()
        # Idle again, unless uvicorn has just started a queued pipelined request. A
        # partial next request that arrived during the response is timed from here.
        if not self.transport.is_closing() and self._idle():
            self._arm_header_deadline()

    def _idle(self) -> bool:
        return self.cycle is None or self.cycle.response_complete

    def _arm_header_deadline(self) -> None:
        self._disarm_header_deadline()
        self._header_deadline = self.loop.call_later(
            self.timeout_keep_alive, self._header_deadline_expired
        )

    def _disarm_header_deadline(self) -> None:
        if self._header_deadline is not None:
            self._header_deadline.cancel()
            self._header_deadline = None

    def _header_deadline_expired(self) -> None:
        self._header_deadline = None
        if not self.transport.is_closing():
            self.transport.close()
