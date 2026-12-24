from types import SimpleNamespace
from typing import Any, cast

import anthropic
import pytest

from kbqa.generate import (
    NO_ANSWER,
    Citation,
    GenerationError,
    fallback_options,
    generate,
    is_refusal,
)
from kbqa.models import SearchHit

HIT = SearchHit(7, 0, "Returns: 30 days.", 0.9, "policy.md", "Policies", "kb://policy.md")


def fake_client(stop_reason: str, content: list[Any]) -> anthropic.Anthropic:
    response = SimpleNamespace(
        model="model",
        stop_reason=stop_reason,
        content=content,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )
    messages = SimpleNamespace(create=lambda **_: response)
    return cast(anthropic.Anthropic, SimpleNamespace(beta=SimpleNamespace(messages=messages)))


def test_joins_text_and_keeps_one_citation_per_chunk() -> None:
    citation = SimpleNamespace(
        type="search_result_location", search_result_index=0, cited_text="30 days"
    )
    content = [
        SimpleNamespace(type="thinking"),
        SimpleNamespace(type="text", text="You have ", citations=None),
        SimpleNamespace(type="text", text="30 days.", citations=[citation, citation]),
    ]

    answer = generate(fake_client("end_turn", content), "model", "Returns?", [HIT])

    assert answer.text == "You have 30 days."
    assert answer.citations == [Citation("Policies", "kb://policy.md", 7, "30 days")]
    assert (answer.input_tokens, answer.output_tokens) == (10, 5)


@pytest.mark.parametrize("index", [None, 3])
def test_an_answer_without_a_valid_citation_is_withheld(index: int | None) -> None:
    citations = [
        SimpleNamespace(type="search_result_location", search_result_index=index, cited_text="x")
    ]
    block = SimpleNamespace(type="text", text="90 days.", citations=citations if index else None)

    answer = generate(fake_client("end_turn", [block]), "model", "Returns?", [HIT])

    assert (answer.text, answer.citations, answer.abstained) == (NO_ANSWER, [], True)


def test_only_the_bare_sentence_is_a_refusal() -> None:
    assert is_refusal(f"  {NO_ANSWER}\n")
    assert not is_refusal(f"Returns take 90 days. {NO_ANSWER}")


def test_no_hits_skips_the_api() -> None:
    client = cast(anthropic.Anthropic, None)

    assert generate(client, "model", "Returns?", []).text == NO_ANSWER


def test_unfinished_answer_raises() -> None:
    with pytest.raises(GenerationError, match="max_tokens"):
        generate(fake_client("max_tokens", []), "model", "Returns?", [HIT])


def test_no_fallback_for_haiku() -> None:
    assert fallback_options("claude-haiku-5-5") == {}
    assert fallback_options("claude-sonnet-5-6")["fallbacks"] == "default"
