from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast

import anthropic
import psycopg
import pytest

from kbqa.agent.loop import LAST_TURN, Agent, run_agent
from kbqa.agent.tools import FINAL_TOOL, tool_params
from kbqa.generate import NO_ANSWER, GenerationError
from kbqa.models import SearchHit

HIT = SearchHit(7, 0, "Returns within **30 days**.", 1.0, "policy.md", "Policies", "kb://policy.md")
CONN = cast(psycopg.Connection, None)


class FakeRetriever:
    def retrieve(self, *args: Any) -> list[SearchHit]:
        return [HIT]


def call(name: str, **arguments: Any) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=f"id-{name}", name=name, input=arguments)


def final(chunk_id: int = 7, quote: str = "within 30 days", answer: str = "30 days.") -> Any:
    citations = [{"chunk_id": chunk_id, "quote": quote}]
    return call(FINAL_TOOL, answer=answer, citations=citations, confidence="high")


def search() -> Any:
    return call("search_documents", query="returns")


class FakeClient:
    """Replies with the scripted turns, one per request."""

    def __init__(self, *turns: list[Any], stop_reason: str = "tool_use") -> None:
        self._turns: Iterator[list[Any]] = iter(turns)
        self.requests: list[list[Any]] = []
        self.stop_reason = stop_reason
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def with_options(self, **kwargs: Any) -> FakeClient:
        return self

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(list(kwargs["messages"]))
        return SimpleNamespace(
            content=next(self._turns),
            stop_reason=self.stop_reason,
            model=kwargs["model"],
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        )


def run(client: FakeClient, **options: Any) -> Any:
    agent = Agent(
        cast(anthropic.Anthropic, client),
        cast(Any, FakeRetriever()),
        "claude-haiku-5-5",
        "claude-haiku-5-5",
        rewrite=False,
        **options,
    )
    return run_agent(agent, CONN, "How long for returns?", ["public"])


def test_searches_then_answers_with_a_checked_citation() -> None:
    result = run(FakeClient([search()], [final()]))

    assert (result.text, result.stop, result.iterations) == ("30 days.", "answered", 2)
    assert [c.chunk_id for c in result.citations] == [7]
    assert result.usage.input_tokens == 200


@pytest.mark.parametrize("bad", [final(chunk_id=99), final(quote="within 90 days")])
def test_invented_citations_are_sent_back(bad: Any) -> None:
    client = FakeClient([search()], [bad], [final()])

    result = run(client)

    assert result.iterations == 3
    assert client.requests[2][-1]["content"][0]["is_error"] is True


def test_never_returns_an_uncited_answer() -> None:
    result = run(FakeClient([search()], [final(chunk_id=99)]), max_iterations=2)

    assert (result.text, result.stop, result.citations) == (NO_ANSWER, "max_iterations", [])


def test_bad_tool_input_is_reported_to_the_model() -> None:
    client = FakeClient([call("search_documents", visibility="internal")], [search()], [final()])

    assert run(client).stop == "answered"
    assert client.requests[1][-1]["content"][0]["is_error"] is True


def test_iteration_limit_warns_and_then_abstains() -> None:
    client = FakeClient([search()], [search()], [search()])

    result = run(client, max_iterations=3)

    assert (result.text, result.stop, result.iterations) == (NO_ANSWER, "max_iterations", 3)
    assert client.requests[2][-1]["content"][-1] == {"type": "text", "text": LAST_TURN}


def test_token_and_time_budgets_stop_the_loop() -> None:
    assert run(FakeClient([search()]), token_budget=50).stop == "token_budget"
    assert run(FakeClient(), time_budget_seconds=0).stop == "time_budget"


def test_refusal_raises() -> None:
    with pytest.raises(GenerationError, match="refusal"):
        run(FakeClient([], stop_reason="refusal"))


def test_no_tool_lets_the_model_choose_visibility() -> None:
    for tool in tool_params():
        schema = cast(dict[str, Any], tool["input_schema"])
        assert "visibility" not in schema["properties"]
        assert schema["additionalProperties"] is False


def test_refusal_needs_no_citation() -> None:
    refusal = call(FINAL_TOOL, answer=NO_ANSWER, citations=[], confidence="low")

    result = run(FakeClient([refusal]))

    assert (result.abstained, result.stop, result.iterations) == (True, "answered", 1)


def test_refusal_with_extra_claims_needs_a_citation() -> None:
    claim = call(FINAL_TOOL, answer=f"It is free. {NO_ANSWER}", citations=[], confidence="low")

    result = run(FakeClient([claim]), max_iterations=1)

    assert (result.text, result.citations) == (NO_ANSWER, [])


def test_low_confidence_can_count_as_abstention() -> None:
    unsure = call(
        FINAL_TOOL,
        answer="30 days.",
        citations=[{"chunk_id": 7, "quote": "within 30 days"}],
        confidence="low",
    )

    assert not run(FakeClient([search()], [unsure])).abstained
    result = run(FakeClient([search()], [unsure]), abstain_on_low_confidence=True)
    assert (result.text, result.citations) == (NO_ANSWER, [])
