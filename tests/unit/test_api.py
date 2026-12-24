from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from kbqa.api import app as api
from kbqa.generate import Answer, Citation


class FakeEmbedder:
    model = "fake"

    def embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        return [[0.0] for _ in texts]


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    seen: dict[str, object] = {}

    def fake_search(conn: object, vector: object, **kwargs: object) -> list[object]:
        seen.update(kwargs)
        return []

    monkeypatch.setattr(api, "search", fake_search)
    api.app.dependency_overrides = {
        api.get_connection: lambda: None,
        api.get_embedder: FakeEmbedder,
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
    assert client.app_state["seen"] == {"visibility": ["public"], "top_k": 5}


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
