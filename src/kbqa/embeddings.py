"""Text embeddings from a local Hugging Face model."""

from collections.abc import Callable
from threading import Lock
from typing import Literal, Protocol

from sentence_transformers import SentenceTransformer

EMBEDDING_DIMENSIONS = 1024  # must match the vector column in the database

InputType = Literal["document", "query"]


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str], input_type: InputType) -> list[list[float]]: ...


class LocalEmbedder:
    """Runs the model in this process. Create one and reuse it: loading is slow."""

    def __init__(self, model: str, batch_size: int = 8) -> None:
        self.model = model
        self._batch_size = batch_size  # small enough for a laptop with 8 GB of memory
        # From the cache if it is there: asking the Hub first is slow, and hangs for minutes
        # on a bad network.
        try:
            self._model = SentenceTransformer(model, local_files_only=True)
        except OSError:
            self._model = SentenceTransformer(model)  # the first run downloads it
        self._lock = Lock()  # API requests run in threads and share this model

    def embed(self, texts: list[str], input_type: InputType) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            vectors = self._model.encode(
                texts,
                # Qwen3 expects an instruction prompt on queries, and none on documents.
                prompt_name="query" if input_type == "query" else None,
                batch_size=self._batch_size,
                normalize_embeddings=True,
            )
        if vectors.shape[1] != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"{self.model} returned {vectors.shape[1]} dimensions, "
                f"expected {EMBEDDING_DIMENSIONS}"
            )
        return vectors.tolist()


class LazyEmbedder:
    """Loads on first use, so that a failed load is an error of the search, which can fall
    back to keywords, and not of the whole request. A failed load is tried again next time."""

    def __init__(self, model: str, load: Callable[[], Embedder]) -> None:
        self.model = model
        self._load = load
        self._embedder: Embedder | None = None
        self._lock = Lock()

    def embed(self, texts: list[str], input_type: InputType) -> list[list[float]]:
        with self._lock:
            if self._embedder is None:
                self._embedder = self._load()
        return self._embedder.embed(texts, input_type)
