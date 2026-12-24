from types import SimpleNamespace
from typing import Any, cast

import anthropic
import httpx2

from kbqa.agent.usage import Usage
from kbqa.condense import Standalone, Summary, condense, trim
from kbqa.models import Turn
from kbqa.sessions import Exchange, Session

HISTORY = [Turn("user", "Standard shipping cost?"), Turn("assistant", "$5.95.")]


class FakeClient:
    def __init__(self, fail: bool = False) -> None:
        self.prompts: list[str] = []
        self.fail = fail
        self.messages = SimpleNamespace(parse=self._parse)

    def _parse(self, **kwargs: Any) -> SimpleNamespace:
        if self.fail:
            raise anthropic.APIConnectionError(request=httpx2.Request("POST", "http://test"))
        self.prompts.append(kwargs["messages"][0]["content"])
        output = kwargs["output_format"]
        parsed = (
            Standalone(question="Expedited shipping cost?")
            if output is Standalone
            else Summary(summary="Asked about the Leather Belt.")
        )
        return SimpleNamespace(
            stop_reason="end_turn",
            parsed_output=parsed,
            model=kwargs["model"],
            usage=SimpleNamespace(input_tokens=10, output_tokens=2),
        )


def fake(client: FakeClient) -> anthropic.Anthropic:
    return cast(anthropic.Anthropic, client)


def test_rewrites_only_when_there_is_history() -> None:
    client, usage = FakeClient(), Usage()

    assert condense(fake(client), "m", [], "And expedited?", usage) == "And expedited?"
    assert client.prompts == []
    assert condense(fake(client), "m", HISTORY, "And expedited?", usage) == (
        "Expedited shipping cost?"
    )
    assert "Standard shipping cost?" in client.prompts[0]
    assert usage.input_tokens == 10


def test_a_failed_rewrite_keeps_the_question() -> None:
    client = fake(FakeClient(fail=True))

    assert condense(client, "m", HISTORY, "And expedited?", Usage()) == "And expedited?"


def long_session() -> Session:
    return Session(turns=[Exchange(i, f"question {i}", "x" * 100) for i in range(1, 8)])


def test_trim_summarizes_old_turns_and_the_rewriter_reads_the_summary() -> None:
    client, usage = FakeClient(), Usage()

    session = trim(fake(client), "m", long_session(), usage, 4, 500)

    assert [t.id for t in session.turns] == [4, 5, 6, 7]
    assert (session.summary, session.summarized_up_to) == ("Asked about the Leather Belt.", 3)
    assert "question 1" in client.prompts[0] and "question 4" not in client.prompts[0]
    condense(fake(client), "m", session.history(), "Its warranty?", usage, session.summary)
    assert "Leather Belt" in client.prompts[1]


def test_short_history_is_left_alone_and_a_failed_summary_is_retried_later() -> None:
    session = long_session()

    assert trim(fake(FakeClient()), "m", session, Usage(), 4, 10_000) == session
    trimmed = trim(fake(FakeClient(fail=True)), "m", session, Usage(), 4, 500)
    assert (len(trimmed.turns), trimmed.summarized_up_to) == (4, 0)
