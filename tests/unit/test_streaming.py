import json
from types import SimpleNamespace
from typing import Any, cast

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from kbqa import service
from kbqa.api import app as api
from kbqa.generate import NO_ANSWER
from kbqa.guardrails import StreamRedactor, redact
from kbqa.llm import Breakers
from kbqa.service import FALLBACK_MODEL, respond
from tests.unit.test_api import HIT, client  # noqa: F401  (a fixture)
from tests.unit.test_service import CONN, SETTINGS, FakeRetriever

TEXT = (
    "Returns are free. Write to jo@example.com or call (415) 555-2671, or use card "
    "4111 1111 1111 1111 as the reference. Support is at support@mansfashion.example, "
    "and the window is 30 days from delivery, which the current policy states plainly."
)


@pytest.mark.parametrize("size", [1, 3, 7, 40, 500])
def test_streamed_text_never_holds_personal_data(size: int) -> None:
    redactor = StreamRedactor()
    sent = ""
    for start in range(0, len(TEXT), size):
        sent += redactor.feed(TEXT[start : start + size])
        assert not any(secret in sent for secret in ("jo@", "555-2", "4111"))

    assert redact(TEXT, record=False).startswith(sent)


class FakeStream:
    def __init__(self, text: str, cited: bool, error: Exception | None) -> None:
        self.text, self.cited, self.error = text, cited, error

    def __enter__(self) -> FakeStream:
        return self

    def __exit__(self, *args: object) -> None:
        pass

    @property
    def text_stream(self) -> Any:
        yield from (self.text[i : i + 10] for i in range(0, len(self.text), 10))
        if self.error:
            raise self.error

    def get_final_message(self) -> SimpleNamespace:
        citation = SimpleNamespace(
            type="search_result_location", search_result_index=0, cited_text="30 days"
        )
        block = SimpleNamespace(
            type="text", text=self.text, citations=[citation] if self.cited else []
        )
        usage = SimpleNamespace(input_tokens=100, output_tokens=10)
        return SimpleNamespace(content=[block], stop_reason="end_turn", model="m", usage=usage)


class StreamingClient:
    def __init__(self, cited: bool = True, broken: tuple[str, ...] = ()) -> None:
        self.cited, self.broken = cited, broken
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs: Any) -> FakeStream:
        request = httpx2.Request("POST", "https://api.anthropic.com")
        error = anthropic.APITimeoutError(request) if kwargs["model"] in self.broken else None
        return FakeStream("The window is 30 days. " * 10, self.cited, error)


def ask(fake: StreamingClient) -> tuple[Any, list[dict[str, str]]]:
    events: list[dict[str, str]] = []
    services = service.Services(
        SETTINGS, cast(anthropic.Anthropic, fake), cast(Any, FakeRetriever()), Breakers()
    )
    return respond(services, CONN, "Returns?", ["public"], on_event=events.append), events


def shown(events: list[dict[str, str]]) -> str:
    text = ""
    for item in events:
        text = "" if item["type"] == "reset" else text + item.get("text", "")
    return text


def test_tokens_arrive_before_the_checked_answer() -> None:
    reply, events = ask(StreamingClient())

    assert [e["message"] for e in events if e["type"] == "status"][-1] == "Writing the answer"
    assert shown(events) and reply.text.startswith(shown(events))


def test_an_uncited_draft_is_replaced_by_the_refusal() -> None:
    reply, events = ask(StreamingClient(cited=False))

    assert shown(events)  # it was shown
    assert reply.text == NO_ANSWER  # and the final answer withdraws it


def test_a_model_that_stops_part_way_is_reset_before_the_fallback() -> None:
    reply, events = ask(StreamingClient(broken=("primary",)))

    assert [e["type"] for e in events].count("reset") == 1
    assert reply.text.startswith(shown(events))
    assert reply.degraded == [FALLBACK_MODEL]


def test_the_stream_ends_with_the_checked_response(
    client: TestClient,  # noqa: F811
) -> None:
    api.app.dependency_overrides[api.get_retriever] = lambda: FakeRetriever([HIT])
    api.app.dependency_overrides[api.get_client] = lambda: StreamingClient()

    response = client.post("/query/stream", json={"question": "Returns?"})
    events = [json.loads(line) for line in response.text.splitlines()]

    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert events[-1]["type"] == "final"
    assert events[-1]["response"]["citations"][0]["chunk_text"] == HIT.content
    assert any(e["type"] == "token" for e in events)
    (record,) = client.app_state["recorder"].records
    assert record.status == 200
    assert "first_token" in [s["name"] for s in record.spans]
    # The slot is free again.
    assert client.post("/query/stream", json={"question": "Again?"}).status_code == 200


def test_refusals_keep_their_status_codes(client: TestClient) -> None:  # noqa: F811
    body = {"question": "Hi?", "session_id": "00000000-0000-0000-0000-000000000009"}

    assert client.post("/query/stream", json=body).status_code == 404
