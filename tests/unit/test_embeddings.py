from typing import Any, cast

import numpy as np
import pytest

from kbqa import embeddings


class FakeModel:
    dimensions = embeddings.EMBEDDING_DIMENSIONS

    cached = True

    def __init__(self, name: str, local_files_only: bool = False) -> None:
        if local_files_only and not self.cached:
            raise OSError("not in the cache")
        self.downloaded = not local_files_only
        self.calls: list[dict[str, Any]] = []

    def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray:
        self.calls.append(kwargs)
        return np.zeros((len(texts), self.dimensions))


@pytest.fixture(autouse=True)
def fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embeddings, "SentenceTransformer", FakeModel)


@pytest.mark.parametrize(("input_type", "prompt"), [("query", "query"), ("document", None)])
def test_prompt_depends_on_input_type(input_type: embeddings.InputType, prompt: str | None) -> None:
    embedder = embeddings.LocalEmbedder("fake")

    vectors = embedder.embed(["a", "b"], input_type)

    assert [len(v) for v in vectors] == [1024, 1024]
    model = cast(FakeModel, embedder._model)
    assert model.calls[0]["prompt_name"] == prompt


def test_no_texts() -> None:
    assert embeddings.LocalEmbedder("fake").embed([], "document") == []


def test_wrong_dimensions_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FakeModel, "dimensions", 384)

    with pytest.raises(ValueError, match="384"):
        embeddings.LocalEmbedder("fake").embed(["a"], "document")


@pytest.mark.parametrize(("cached", "downloaded"), [(True, False), (False, True)])
def test_downloads_only_what_is_not_cached(
    monkeypatch: pytest.MonkeyPatch, cached: bool, downloaded: bool
) -> None:
    monkeypatch.setattr(FakeModel, "cached", cached)

    model = cast(FakeModel, embeddings.LocalEmbedder("fake")._model)

    assert model.downloaded is downloaded
