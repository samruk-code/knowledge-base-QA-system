from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from kbqa.chunking import fixed_size
from kbqa.config import get_settings
from kbqa.db import apply_schema, connect
from kbqa.embeddings import InputType
from kbqa.ingest import ingest_directory
from kbqa.search import search


class FakeEmbedder:
    model = "fake"

    def embed(self, texts: list[str], input_type: InputType) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * 1024
        vector[0 if "shipping" in text.lower() else 1] = 1.0
        return vector


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A throwaway schema, so tests never touch ingested data."""
    with connect(get_settings().database_url) as conn:
        conn.execute("DROP SCHEMA IF EXISTS kbqa_test CASCADE")
        conn.execute("CREATE SCHEMA kbqa_test")
        conn.execute("SET search_path TO kbqa_test, public")
        apply_schema(conn)
        yield conn
        conn.execute("DROP SCHEMA kbqa_test CASCADE")


def test_ingest_then_search(conn: psycopg.Connection, tmp_path: Path) -> None:
    (tmp_path / "returns.md").write_text("# Returns\n\nReturn within 30 days.")
    (tmp_path / "shipping.md").write_text("# Shipping\n\nShipping costs $5.95.")
    chunker, embedder = fixed_size(1200, 200), FakeEmbedder()
    query = embedder.embed(["shipping cost?"], "query")[0]

    assert ingest_directory(conn, tmp_path, chunker, embedder) == 2
    assert ingest_directory(conn, tmp_path, chunker, embedder) == 0
    assert search(conn, query, ["public"])[0].source_path == "shipping.md"
    assert search(conn, query, ["internal"]) == []

    (tmp_path / "shipping.md").unlink()
    ingest_directory(conn, tmp_path, chunker, embedder)
    assert [hit.source_path for hit in search(conn, query, ["public"])] == ["returns.md"]


def test_empty_directory_does_not_delete(conn: psycopg.Connection, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no documents"):
        ingest_directory(conn, tmp_path, fixed_size(10, 0), FakeEmbedder())
