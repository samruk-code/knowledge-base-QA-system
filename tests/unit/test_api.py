from collections.abc import Iterator
from datetime import date
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from kbqa.api import app as api
from kbqa.generate import Answer, Citation
from kbqa.search import Filters
from kbqa.sessions import Exchange, Session

SESSION_ID = UUID("00000000-0000-0000-0000-000000000001")


class FakeRetriever:
    def __init__(self, seen: dict[str, object]) -> None:
        self.seen = seen

    def retrieve(self, conn: object, question: str, **kwargs: object) -> list[object]:
        self.seen.update(kwargs)
        return []


class FakeSessions:
    def __init__(self) -> None:
        self.turns: list[Exchange] = []

    def load(self, session_id: UUID) -> Session | None:
        return Session(turns=list(self.turns)) if session_id == SESSION_ID else None

    def save(self, session_id: UUID | None, session: Session, *turn: object) -> UUID:
        question, _, answer, _ = turn
        self.turns.append(Exchange(len(self.turns) + 1, str(question), str(answer)))
        return SESSION_ID


@pytest.fixture
def client() -> Iterator[TestClient]:
    seen: dict[str, object] = {}
    sessions = FakeSessions()
    api.app.dependency_overrides = {
        api.get_sessions: lambda: sessions,
        api.get_connection: lambda: None,
        api.get_retriever: lambda: FakeRetriever(seen),
        api.get_client: lambda: None,
    }
    test_client = TestClient(api.app)
    test_client.app_state["seen"] = seen
    test_client.app_state["sessions"] = sessions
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
    monkeypatch.setattr(api, "generate", lambda *args: answer)

    body = client.post("/query", json={"question": "Returns?"}).json()

    assert body["answer"] == "30 days."
    assert body["citations"][0]["url"] == "kb://policy.md"


def test_follow_up_is_rewritten_before_answering(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    answer = Answer("$12.95.", [Citation("Policies", "kb://policy.md", 7, "$12.95")], 10, 5)
    monkeypatch.setattr(
        api, "generate", lambda _, __, question, ___: asked.append(question) or answer
    )
    monkeypatch.setattr(api, "condense", lambda *args: "What does expedited shipping cost?")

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
