"""Request ids, JSON logs and the spans of a request's trace.

The current request is kept in context variables, so that code deep in the pipeline can record
what it did without passing anything down. Outside a request, recording does nothing.
"""

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from starlette.types import ASGIApp, Message, Receive, Scope, Send

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


@dataclass
class Trace:
    started: float = field(default_factory=time.monotonic)
    spans: list[dict[str, Any]] = field(default_factory=list)

    def elapsed(self) -> float:
        return time.monotonic() - self.started


_trace: ContextVar[Trace | None] = ContextVar("trace", default=None)


@contextmanager
def tracing() -> Iterator[Trace]:
    trace = Trace()
    token = _trace.set(trace)
    try:
        yield trace
    finally:
        _trace.reset(token)


@contextmanager
def span(name: str, **data: Any) -> Iterator[dict[str, Any]]:
    """Time a step. Add what it found to the yielded dict."""
    trace = _trace.get()
    if trace is None:
        yield data
        return
    at = trace.elapsed()
    try:
        yield data
    except BaseException as error:
        data["error"] = type(error).__name__
        raise
    finally:
        seconds = trace.elapsed() - at
        trace.spans.append({"name": name, "at": round(at, 3), "seconds": round(seconds, 3), **data})


def event(name: str, **data: Any) -> None:
    """Something that happened, with no duration."""
    trace = _trace.get()
    if trace is not None:
        trace.spans.append({"name": name, "at": round(trace.elapsed(), 3), **data})


def request_id() -> str | None:
    return _request_id.get()


class JsonFormatter(logging.Formatter):
    """One JSON object per line. `clean` removes personal data from text."""

    def __init__(self, clean: Any) -> None:
        super().__init__()
        self._clean = clean

    def format(self, record: logging.LogRecord) -> str:
        line = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": _request_id.get(),
            "message": self._clean(record.getMessage()),
        }
        if record.exc_info:
            line["traceback"] = self._clean(self.formatException(record.exc_info))
        return json.dumps(line)


class RequestId:
    """Name each request. The id is always made here, never taken from the client."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        identifier = str(uuid4())
        token = _request_id.set(identifier)

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [*message.get("headers", []), (b"x-request-id", identifier.encode())]
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            _request_id.reset(token)
