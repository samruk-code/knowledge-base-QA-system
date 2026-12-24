"""Cross-encoder reranking with a local Hugging Face model."""

from collections.abc import Callable
from threading import Lock
from typing import Protocol

from sentence_transformers import CrossEncoder


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class LocalReranker:
    """Reads the query and a chunk together. Create one and reuse it: loading is slow."""

    def __init__(self, model: str, batch_size: int = 8) -> None:
        self._batch_size = batch_size
        self._model = CrossEncoder(model)
        self._lock = Lock()  # API requests run in threads and share this model

    def score(self, query: str, texts: list[str]) -> list[float]:
        with self._lock:
            pairs = [(query, text) for text in texts]
            return self._model.predict(pairs, batch_size=self._batch_size).tolist()


class LazyReranker:
    """Loads on first use, so that a failed load only costs the reranking."""

    def __init__(self, load: Callable[[], Reranker]) -> None:
        self._load = load
        self._reranker: Reranker | None = None
        self._lock = Lock()

    def score(self, query: str, texts: list[str]) -> list[float]:
        with self._lock:
            if self._reranker is None:
                self._reranker = self._load()
        return self._reranker.score(query, texts)
