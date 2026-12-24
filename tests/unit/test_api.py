from collections.abc import Iterator
from datetime import date

import pytest
from fastapi.testclient import TestClient

from kbqa.api import app as api
from kbqa.generate import Answer, Citation
from kbqa.search import Filters


class FakeRetriever:
    def __init__(self, seen: dict[str, object]) -> None:
        self.seen = seen

    def retrieve(self, conn: object, question: str, **kwargs: object) -> list[object]:
        self.seen.update(kwargs)
        return []


@pytest.fixture
def client() -> Iterator[TestClient]:
    seen: dict[str, object] = {}
    api.app.dependency_overrides = {
        api.get_connection: lambda: None,
        api.get_retriever: lambda: FakeRetriever(seen),
        api.get_client: lambda: None,
    }
    test_client = TestClient(api.app)
    test_client.app_state["seen"] = seen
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
