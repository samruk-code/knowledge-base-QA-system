import json
import logging

import pytest

from kbqa.agent.usage import Tokens, Usage
from kbqa.guardrails import redact
from kbqa.observability import JsonFormatter, event, span, tracing
from kbqa.ratelimit import RateLimiter


def test_spans_are_recorded_only_inside_a_trace() -> None:
    with span("ignored"):
        pass
    with tracing() as trace:
        with span("search", query="q") as data:
            data["found"] = 2
        event("blocked")
        with pytest.raises(ValueError), span("model_call"):
            raise ValueError

    assert [s["name"] for s in trace.spans] == ["search", "blocked", "model_call"]
    assert trace.spans[0]["found"] == 2 and "seconds" in trace.spans[0]
    assert trace.spans[2]["error"] == "ValueError"


def test_log_lines_are_json_without_personal_data() -> None:
    formatter = JsonFormatter(lambda text: redact(text, record=False))
    record = logging.LogRecord("kbqa", logging.INFO, "", 0, "from %s", ("a@b.com",), None)

    line = json.loads(formatter.format(record))

    assert (line["message"], line["request_id"]) == ("from [redacted email]", None)


def test_cached_tokens_are_counted_and_priced() -> None:
    usage = Usage()
    usage.add("claude-sonnet-5-6", Tokens(1_000_000, 100_000, 1_000_000, 1_000_000))

    assert usage.input_tokens == 3_000_000
    assert usage.cost_usd == pytest.approx(2.0 + 1.0 + 0.10 + 2.50)


def test_an_unknown_model_is_not_free() -> None:
    usage = Usage()
    usage.add("claude-something-else", Tokens(1_000_000))

    assert usage.cost_usd == pytest.approx(4.0)


def test_rate_limit_refills_over_time() -> None:
    now = [0.0]
    limiter = RateLimiter(2, clock=lambda: now[0])

    assert [limiter.wait("a"), limiter.wait("a"), limiter.wait("a")] == [0, 0, 30]
    assert limiter.wait("b") == 0
    now[0] = 30.0
    assert limiter.wait("a") == 0
    assert RateLimiter(0).wait("a") == 0
