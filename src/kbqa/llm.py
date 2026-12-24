"""The Claude client's limits, and a circuit breaker for calls to it.

The SDK already retries connection errors, 429 and 5xx with backoff, so nothing here retries.
"""

import time
from collections.abc import Callable
from threading import Lock

import anthropic

from kbqa.config import Settings

SMALL_MODEL_TIMEOUT_SECONDS = 10.0  # rewriting, summaries and scope checks can be skipped


def make_client(settings: Settings) -> anthropic.Anthropic:
    # None lets the SDK use an `ant auth login` sign-in.
    api_key = settings.anthropic_api_key.get_secret_value() or None
    return anthropic.Anthropic(
        api_key=api_key,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


def is_transient(error: BaseException) -> bool:
    """A fault of the service, which may pass. A 400 or 401 is ours and will not."""
    if isinstance(error, anthropic.APIConnectionError):  # includes timeouts
        return True
    if isinstance(error, anthropic.APIStatusError):
        return error.status_code in (408, 429) or error.status_code >= 500
    return False


class CircuitOpen(Exception):
    """The call was not made, because recent ones kept failing."""


class CircuitBreaker:
    """Opens after `threshold` transient failures in a row. After `reset_seconds` it lets one
    call through, and closes again if that call succeeds."""

    def __init__(
        self,
        threshold: int = 5,
        reset_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = threshold
        self._reset_seconds = reset_seconds
        self._clock = clock
        self._lock = Lock()  # API requests run in threads and share the breaker
        self._failures = 0
        self._opened_at: float | None = None
        self._probing = False

    def call[Result](self, function: Callable[[], Result]) -> Result:
        with self._lock:
            if self._opened_at is not None:
                if self._probing or self._clock() - self._opened_at < self._reset_seconds:
                    raise CircuitOpen
                self._probing = True
        try:
            result = function()
        except BaseException as error:
            with self._lock:
                self._probing = False
                if is_transient(error):
                    self._failures += 1
                    if self._failures >= self._threshold:
                        self._opened_at = self._clock()
            raise
        with self._lock:
            self._failures, self._opened_at, self._probing = 0, None, False
        return result


class Breakers:
    """One breaker per model, so that a failing primary does not block its fallback."""

    def __init__(self, threshold: int = 5, reset_seconds: float = 30.0) -> None:
        self._threshold = threshold
        self._reset_seconds = reset_seconds
        self._lock = Lock()
        self._by_model: dict[str, CircuitBreaker] = {}

    def get(self, model: str) -> CircuitBreaker:
        with self._lock:
            if model not in self._by_model:
                self._by_model[model] = CircuitBreaker(self._threshold, self._reset_seconds)
            return self._by_model[model]
