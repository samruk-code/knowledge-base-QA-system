import contextlib
from collections.abc import Iterator
from datetime import date
from uuid import UUID

import psycopg
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import SecretStr

from kbqa import service
from kbqa.api import app as api
from kbqa.config import ApiKey, Settings, get_settings
from kbqa.generate import Answer, Citation
from kbqa.models import SearchHit
from kbqa.ratelimit import Limits
from kbqa.search import Filters
from kbqa.sessions import Exchange, Session
from kbqa.tracestore import RequestRecord

SESSION_ID = UUID("00000000-0000-0000-0000-000000000001")


HIT = SearchHit(7, 0, "Returns within 30 days.", 1.0, "policy.md", "Policies", "kb://policy.md")


class FakeRetriever:
    def __init__(self, seen: dict[str, object]) -> None:
        self.seen = seen
        self.hits: list[SearchHit] = []

    def retrieve(self, conn: object, question: str, **kwargs: object) -> list[SearchHit]:
        self.seen.update({k: v for k, v in kwargs.items() if k != "degraded"})
        return self.hits


class FakeSessions:
    def __init__(self) -> None:
        self.turns: list[Exchange] = []
        self.owners: list[str] = []

    def load(self, session_id: UUID, owner: str) -> Session | None:
        return Session(turns=list(self.turns)) if session_id == SESSION_ID else None

    def save(self, session_id: UUID | None, session: Session, *turn: object) -> UUID:
        question, _, answer, _, owner = turn
        self.owners.append(str(owner))
        self.turns.append(Exchange(len(self.turns) + 1, str(question), str(answer)))
        return SESSION_ID


class FakeRecorder:
    def __init__(self) -> None:
        self.records: list[RequestRecord] = []

    def save(self, record: RequestRecord) -> None:
        self.records.append(record)


@pytest.fixture
def client() -> Iterator[TestClient]:
    seen: dict[str, object] = {}
    sessions = FakeSessions()
    recorder = FakeRecorder()
    limits = Limits(1000, 2, 4)
    api.app.dependency_overrides = {
        api.get_recorder: lambda: recorder,
        api.get_budget: lambda: lambda conn: None,
        api.get_connector: lambda: lambda: contextlib.nullcontext(None),
        api.get_store: lambda: lambda conn: sessions,
        api.get_limits: lambda: limits,
        get_settings: lambda: Settings.model_construct(),
        api.get_sessions: lambda: sessions,
        api.get_connection: lambda: None,
        api.get_retriever: lambda: FakeRetriever(seen),
        api.get_client: lambda: None,
    }
    test_client = TestClient(api.app)
    test_client.app_state["seen"] = seen
    test_client.app_state["sessions"] = sessions
    test_client.app_state["recorder"] = recorder
    test_client.app_state["limits"] = limits
    yield test_client
    api.app.dependency_overrides = {}


def test_query_searches_public_documents_only(client: TestClient) -> None:
    response = client.post("/query", json={"question": "Hi?", "visibility": ["internal"]})

    assert response.status_code == 200
    assert response.json()["citations"] == []
    assert client.app_state["seen"] == {"visibility": ["public"], "top_k": 5, "filters": Filters()}


def test_query_passes_metadata_filters(client: TestClient) -> None:
    body = {"question": "Hi?", "doc_type": "policy", "updated_after": "2026-01-01"}

    assert client.post("/query", json=body).status_code == 200
    assert client.app_state["seen"]["filters"] == Filters("policy", date(2026, 1, 1))


@pytest.mark.parametrize("body", [{"question": ""}, {"question": "q", "top_k": 11}])
def test_query_rejects_bad_input(client: TestClient, body: dict[str, object]) -> None:
    assert client.post("/query", json=body).status_code == 422


def test_query_returns_answer_with_citations(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = Answer("30 days.", [Citation("Policies", "kb://policy.md", 7, "30 days")], 10, 5)
    monkeypatch.setattr(service, "generate", lambda *args: answer)

    body = client.post("/query", json={"question": "Returns?"}).json()

    assert body["answer"] == "30 days."
    assert body["citations"][0]["url"] == "kb://policy.md"


def test_follow_up_is_rewritten_before_answering(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    answer = Answer("$12.95.", [Citation("Policies", "kb://policy.md", 7, "$12.95")], 10, 5)
    monkeypatch.setattr(
        service, "generate", lambda _, __, question, ___: asked.append(question) or answer
    )
    monkeypatch.setattr(service, "condense", lambda *args: "What does expedited shipping cost?")

    first = client.post("/query", json={"question": "Standard shipping cost?"}).json()
    body = {"question": "And expedited?", "session_id": first["session_id"]}
    second = client.post("/query", json=body).json()

    assert asked == ["Standard shipping cost?", "What does expedited shipping cost?"]
    assert second["session_id"] == first["session_id"]
    assert not second["abstained"]
    # The history keeps what the customer typed.
    assert [t.question for t in client.app_state["sessions"].turns][1] == "And expedited?"


def test_unknown_session_is_not_found(client: TestClient) -> None:
    body = {"question": "Hi?", "session_id": "00000000-0000-0000-0000-000000000009"}

    assert client.post("/query", json=body).status_code == 404
    assert client.app_state["sessions"].turns == []


def test_blank_and_oversized_input_is_refused(client: TestClient) -> None:
    assert client.post("/query", json={"question": "   "}).status_code == 422
    assert client.post("/query", json={"question": "a\u0000b"}).status_code == 422
    assert client.post("/query", json={"question": "q" * 20_000}).status_code == 413


def test_an_unknown_key_is_refused(client: TestClient) -> None:
    response = client.post("/query", json={"question": "Hi?"}, headers={"X-API-Key": "nope"})

    assert response.status_code == 401


def test_a_key_sets_what_is_searched_and_owns_the_session(client: TestClient) -> None:
    keys = {"staff": ApiKey(key=SecretStr("s3cret"), visibility=["public", "internal"])}
    api.app.dependency_overrides[get_settings] = lambda: Settings.model_construct(api_keys=keys)

    response = client.post("/query", json={"question": "Hi?"}, headers={"X-API-Key": "s3cret"})

    assert response.status_code == 200
    assert client.app_state["seen"]["visibility"] == ["public", "internal"]
    assert client.app_state["sessions"].owners == ["staff"]


def test_database_down_is_unavailable(client: TestClient) -> None:
    def down() -> None:
        raise psycopg.OperationalError("connection refused")

    api.app.dependency_overrides[api.get_connection] = down

    response = client.post("/query", json={"question": "Hi?"})

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "10"
    assert response.json() == {"detail": api.UNAVAILABLE}


def test_every_question_leaves_a_trace(client: TestClient) -> None:
    response = client.post("/query", json={"question": "I am a@b.com. Hi?"})

    (record,) = client.app_state["recorder"].records
    assert str(record.id) == response.headers["X-Request-ID"] == response.json()["request_id"]
    assert (record.status, record.principal, record.abstained) == (200, "anonymous", True)
    assert record.question == "I am [redacted email]. Hi?"
    assert [s["name"] for s in record.spans] == ["redacted", "outcome"]


def test_failed_requests_leave_a_trace_too(client: TestClient) -> None:
    body = {"question": "Hi?", "session_id": "00000000-0000-0000-0000-000000000009"}
    client.post("/query", json=body)

    assert [r.status for r in client.app_state["recorder"].records] == [404]


def test_too_many_requests_are_refused(client: TestClient) -> None:
    limits = Limits(1, 2, 4)
    api.app.dependency_overrides[api.get_limits] = lambda: limits

    assert client.post("/query", json={"question": "Hi?"}).status_code == 200
    response = client.post("/query", json={"question": "Hi?"})

    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) > 0


def test_wrong_keys_are_limited(client: TestClient) -> None:
    def ask() -> int:
        headers = {"X-API-Key": "guess"}
        return client.post("/query", json={"question": "Hi?"}, headers=headers).status_code

    assert [ask(), ask(), ask()] == [401, 401, 429]


def test_a_busy_server_refuses_at_once(client: TestClient) -> None:
    limits = Limits(1000, 2, 1)
    api.app.dependency_overrides[api.get_limits] = lambda: limits
    limits.slots.acquire()

    assert client.post("/query", json={"question": "Hi?"}).status_code == 429
    limits.slots.release()
    assert client.post("/query", json={"question": "Hi?"}).status_code == 200
    assert client.post("/query", json={"question": "Hi?"}).status_code == 200  # released


def test_a_trace_that_cannot_be_saved_does_not_fail_the_request(client: TestClient) -> None:
    settings = Settings.model_construct(database_url="postgresql://u:p@127.0.0.1:1/none")
    api.app.dependency_overrides[api.get_recorder] = lambda: api.Recorder(settings)

    assert client.post("/query", json={"question": "Hi?"}).status_code == 200


def test_the_daily_limit_refuses_questions(client: TestClient) -> None:
    def spent(conn: object) -> None:
        raise HTTPException(429, api.DAILY_LIMIT)

    api.app.dependency_overrides[api.get_budget] = lambda: spent

    for path in ("/query", "/query/stream"):
        assert client.post(path, json={"question": "Hi?"}).status_code == 429


def test_only_a_trusted_front_end_can_name_the_visitor(client: TestClient) -> None:
    settings = Settings.model_construct(proxy_secret=SecretStr("front"))
    api.app.dependency_overrides[get_settings] = lambda: settings
    limits = Limits(1, 2, 4)
    api.app.dependency_overrides[api.get_limits] = lambda: limits

    def ask(address: str, secret: str) -> int:
        headers = {"X-Client-Address": address, "X-Proxy-Secret": secret}
        return client.post("/query", json={"question": "Hi?"}, headers=headers).status_code

    assert [ask("1.1.1.1", "front"), ask("2.2.2.2", "front")] == [200, 200]
    assert [ask("3.3.3.3", "guess"), ask("4.4.4.4", "guess")] == [200, 429]
