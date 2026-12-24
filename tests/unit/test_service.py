"""Failure injection: each way a dependency can fail has one defined result."""

from types import SimpleNamespace
from typing import Any, cast

import anthropic
import httpx2
import psycopg
import pytest

from kbqa import retrieval, service
from kbqa.config import Settings
from kbqa.generate import NO_ANSWER, Citation
from kbqa.llm import Breakers
from kbqa.models import SearchHit
from kbqa.observability import tracing
from kbqa.retrieval import KEYWORD_ONLY, UNRANKED, Retriever
from kbqa.service import (
    AGENT_FALLBACK,
    COST_CAP,
    FALLBACK_MODEL,
    NO_GENERATION,
    UNAVAILABLE,
    Services,
    respond,
)

REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
CONN = cast(psycopg.Connection, None)
HIT = SearchHit(7, 0, "Returns within 30 days.", 1.0, "policy.md", "Policies", "kb://policy.md")
SETTINGS = Settings.model_construct(llm_model="primary", fallback_model="backup")


class FakeRetriever:
    def __init__(self, hits: list[SearchHit] | None = None) -> None:
        self.hits = [HIT] if hits is None else hits
        self.asked: list[str] = []

    def retrieve(self, conn: object, question: str, *args: Any, **kwargs: Any) -> list[SearchHit]:
        self.asked.append(question)
        return self.hits


class FakeMessages:
    """Fails for the models in `errors`, and answers with a citation otherwise."""

    def __init__(self, errors: dict[str, Exception] | None = None) -> None:
        self.errors = errors or {}
        self.called: list[str] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        model = kwargs["model"]
        self.called.append(model)
        if model in self.errors:
            raise self.errors[model]
        citation = SimpleNamespace(
            type="search_result_location", search_result_index=0, cited_text="30 days"
        )
        block = SimpleNamespace(type="text", text="30 days.", citations=[citation])
        usage = SimpleNamespace(input_tokens=100, output_tokens=10)
        return SimpleNamespace(content=[block], stop_reason="end_turn", model=model, usage=usage)


def services(
    messages: FakeMessages,
    retriever: FakeRetriever | None = None,
    settings: Settings = SETTINGS,
    breakers: Breakers | None = None,
) -> Services:
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    client.with_options = lambda **_: client
    return Services(
        settings,
        cast(anthropic.Anthropic, client),
        cast(Retriever, retriever or FakeRetriever()),
        breakers or Breakers(),
    )


def timeout() -> Exception:
    return anthropic.APITimeoutError(REQUEST)


def bad_request() -> Exception:
    response = httpx2.Response(400, request=REQUEST)
    return anthropic.BadRequestError("bad", response=response, body=None)


def test_a_normal_answer_is_not_degraded() -> None:
    reply = respond(services(FakeMessages()), CONN, "Returns?", ["public"])

    assert (reply.text, reply.degraded, reply.usage.input_tokens) == ("30 days.", [], 100)


def test_primary_failure_uses_the_fallback_model() -> None:
    messages = FakeMessages({"primary": timeout()})

    reply = respond(services(messages), CONN, "Returns?", ["public"])

    assert messages.called == ["primary", "backup"]
    assert (reply.text, reply.degraded) == ("30 days.", [FALLBACK_MODEL])


def test_both_models_failing_returns_the_passages() -> None:
    messages = FakeMessages({"primary": timeout(), "backup": timeout()})

    reply = respond(services(messages), CONN, "Returns?", ["public"])

    assert (reply.text, reply.abstained, reply.degraded) == (UNAVAILABLE, False, [NO_GENERATION])
    assert reply.citations == [Citation("Policies", "kb://policy.md", 7, HIT.content)]


def test_an_open_circuit_skips_the_primary() -> None:
    breakers = Breakers(threshold=1)
    messages = FakeMessages({"primary": timeout()})
    respond(services(messages, breakers=breakers), CONN, "Returns?", ["public"])
    messages.called.clear()

    reply = respond(services(messages, breakers=breakers), CONN, "Returns?", ["public"])

    assert messages.called == ["backup"]
    assert reply.degraded == [FALLBACK_MODEL]


def test_a_rejected_request_is_not_hidden_by_the_fallback() -> None:
    messages = FakeMessages({"primary": bad_request()})

    with pytest.raises(anthropic.BadRequestError):
        respond(services(messages), CONN, "Returns?", ["public"])
    assert messages.called == ["primary"]


def test_nothing_retrieved_means_no_answer_and_no_call() -> None:
    messages = FakeMessages()

    reply = respond(services(messages, FakeRetriever([])), CONN, "Returns?", ["public"])

    assert (reply.text, reply.abstained, messages.called) == (NO_ANSWER, True, [])


def test_a_failing_agent_falls_back_to_the_pipeline() -> None:
    settings = SETTINGS.model_copy(update={"agent_model": "agent", "agent_rewrite": False})
    messages = FakeMessages({"agent": timeout()})

    reply = respond(
        services(messages, settings=settings), CONN, "Returns?", ["public"], mode="agent"
    )

    assert messages.called == ["agent", "primary"]
    assert (reply.text, reply.degraded) == ("30 days.", [AGENT_FALLBACK])


def test_an_agent_out_of_budget_does_not_claim_the_answer_is_missing() -> None:
    settings = SETTINGS.model_copy(
        update={"agent_time_budget_seconds": 0.0, "agent_rewrite": False}
    )

    reply = respond(
        services(FakeMessages(), settings=settings), CONN, "Returns?", ["public"], mode="agent"
    )

    assert (reply.text, reply.degraded) == ("30 days.", [AGENT_FALLBACK])


def test_personal_data_is_removed_on_the_way_in_and_out() -> None:
    retriever = FakeRetriever([])

    reply = respond(services(FakeMessages(), retriever), CONN, "I am a@b.com, returns?", ["public"])

    assert retriever.asked == ["I am [redacted email], returns?"]
    assert reply.question == "I am [redacted email], returns?"


def test_a_blocked_question_is_not_searched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "in_scope", lambda *args: False)
    retriever = FakeRetriever()
    settings = SETTINGS.model_copy(update={"scope_check": True})

    reply = respond(services(FakeMessages(), retriever, settings), CONN, "Hi", ["public"])

    assert (reply.text, reply.abstained, retriever.asked) == (service.BLOCKED, True, [])


class Failing:
    model = "fake"

    def embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        raise RuntimeError("out of memory")

    def score(self, query: str, texts: list[str]) -> list[float]:
        raise RuntimeError("out of memory")


def test_a_failed_embedder_leaves_keyword_search(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retrieval, "bm25_search", lambda *args: [HIT])
    degraded: list[str] = []

    hits = Retriever(Failing(), "dense").retrieve(CONN, "q", ["public"], degraded=degraded)

    assert (hits, degraded) == ([HIT], [KEYWORD_ONLY])


def test_a_failed_reranker_leaves_the_search_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retrieval, "bm25_search", lambda *args: [HIT])
    degraded: list[str] = []

    hits = Retriever(Failing(), "bm25", Failing()).retrieve(
        CONN, "q", ["public"], degraded=degraded
    )

    assert (hits, degraded) == ([HIT], [UNRANKED])


def test_a_database_error_is_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    def down(*args: Any) -> None:
        raise psycopg.OperationalError("down")

    monkeypatch.setattr(retrieval, "bm25_search", down)
    with pytest.raises(psycopg.OperationalError):
        Retriever(Failing(), "bm25").retrieve(CONN, "q", ["public"])


def test_the_cost_cap_stops_model_calls() -> None:
    messages = FakeMessages()
    settings = SETTINGS.model_copy(update={"max_request_cost_usd": 0.0})

    reply = respond(services(messages, settings=settings), CONN, "Returns?", ["public"])

    assert messages.called == []
    assert (reply.text, reply.degraded) == (UNAVAILABLE, [COST_CAP, NO_GENERATION])


def test_a_trace_says_why_the_fallback_answered() -> None:
    settings = SETTINGS.model_copy(update={"llm_model": "claude-haiku-5-5"})
    messages = FakeMessages({"claude-haiku-5-5": timeout()})

    with tracing() as trace:
        respond(services(messages, settings=settings), CONN, "Returns?", ["public"])

    calls = [s for s in trace.spans if s["name"] == "model_call"]
    assert [(c["model"], c.get("error")) for c in calls] == [
        ("claude-haiku-5-5", "APITimeoutError"),
        ("backup", None),
    ]
    assert trace.spans[-1]["name"] == "outcome"
    assert trace.spans[-1]["degraded"] == [FALLBACK_MODEL]
