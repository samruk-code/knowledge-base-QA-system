import anthropic
import httpx2
import pytest

from kbqa.llm import CircuitBreaker, CircuitOpen, is_transient

REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(code: int) -> anthropic.APIStatusError:
    response = httpx2.Response(code, request=REQUEST)
    return anthropic.APIStatusError("failed", response=response, body=None)


def fail(error: Exception) -> None:
    raise error


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        (anthropic.APITimeoutError(REQUEST), True),
        (anthropic.APIConnectionError(request=REQUEST), True),
        (status_error(429), True),
        (status_error(529), True),
        (status_error(400), False),
        (status_error(401), False),
        (ValueError(), False),
    ],
)
def test_only_service_faults_are_transient(error: Exception, transient: bool) -> None:
    assert is_transient(error) is transient


def test_breaker_opens_then_lets_one_probe_through() -> None:
    now = [0.0]
    breaker = CircuitBreaker(threshold=2, reset_seconds=30, clock=lambda: now[0])
    for _ in range(2):
        with pytest.raises(anthropic.APITimeoutError):
            breaker.call(lambda: fail(anthropic.APITimeoutError(REQUEST)))
    with pytest.raises(CircuitOpen):
        breaker.call(lambda: "not called")

    now[0] = 31.0  # the probe fails, so it opens again
    with pytest.raises(anthropic.APITimeoutError):
        breaker.call(lambda: fail(anthropic.APITimeoutError(REQUEST)))
    with pytest.raises(CircuitOpen):
        breaker.call(lambda: "not called")

    now[0] = 62.0
    assert breaker.call(lambda: "ok") == "ok"
    assert breaker.call(lambda: "ok") == "ok"


def test_our_own_mistakes_do_not_open_the_breaker() -> None:
    breaker = CircuitBreaker(threshold=1)
    with pytest.raises(anthropic.APIStatusError):
        breaker.call(lambda: fail(status_error(400)))
    assert breaker.call(lambda: "ok") == "ok"
