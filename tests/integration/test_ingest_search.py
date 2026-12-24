from collections.abc import Iterator
from datetime import date
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest

from kbqa.chunking import fixed_size
from kbqa.config import get_settings
from kbqa.db import apply_schema, connect
from kbqa.embeddings import InputType
from kbqa.ingest import ingest_directory
from kbqa.search import NO_FILTERS, Filters, bm25_search, document_chunks
from kbqa.search import dense_search as search
from kbqa.sessions import Session, SessionStore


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


def test_bm25_and_filters(conn: psycopg.Connection, tmp_path: Path) -> None:
    (tmp_path / "policy.md").write_text(
        "# Policy\n\nLast updated: 2026-01-01\n\nItem MF-AC-5002 is final sale."
    )
    (tmp_path / "product_descriptions.md").write_text(
        "# Products\n\nLast updated: 2026-12-09\n\nMF-AC-5001 is an item. Item details."
    )
    embedder = FakeEmbedder()
    ingest_directory(conn, tmp_path, fixed_size(1200, 200), embedder)

    def found(filters: Filters = NO_FILTERS, text: str = "Is item MF-AC-5002 sold?") -> list[str]:
        return [h.source_path for h in bm25_search(conn, text, ["public"], 5, filters)]

    # The rare term outweighs the document that repeats the common one.
    assert found() == ["policy.md", "product_descriptions.md"]
    assert found(text="zebra") == []
    assert found(Filters(doc_type="product")) == ["product_descriptions.md"]
    assert found(Filters(updated_after=date(2026, 6, 1))) == ["product_descriptions.md"]
    assert found(Filters(updated_before=date(2026, 1, 1))) == ["policy.md"]
    assert bm25_search(conn, "item", ["internal"]) == []
    query = embedder.embed(["item"], "query")[0]
    dense = search(conn, query, ["public"], 5, Filters(doc_type="policy"))
    assert [h.source_path for h in dense] == ["policy.md"]


def test_document_tool_respects_visibility(conn: psycopg.Connection, tmp_path: Path) -> None:
    (tmp_path / "secret.md").write_text("# Secret\n\nSalaries.")
    ingest_directory(conn, tmp_path, fixed_size(1200, 200), FakeEmbedder())

    assert [h.chunk_index for h in document_chunks(conn, "secret.md", ["public"])] == [0]
    conn.execute("UPDATE documents SET visibility = 'internal'")
    assert document_chunks(conn, "secret.md", ["public"]) == []


def test_sessions_are_separate_and_summaries_hide_old_turns(conn: psycopg.Connection) -> None:
    store = SessionStore(conn)
    first = store.save(None, Session(), "q1", "q1", "a1", [1, 2])
    other = store.save(None, Session(), "other", "other", "a", [])
    store.save(first, Session(), "q2", "q2", "a2", [])

    loaded = store.load(first)
    assert loaded is not None
    assert [(t.question, t.answer) for t in loaded.turns] == [("q1", "a1"), ("q2", "a2")]
    assert store.load(uuid4()) is None

    summarized = Session("about q1", loaded.turns[0].id, loaded.turns[1:])
    store.save(first, summarized, "q3", "q3", "a3", [])
    store.save(first, Session(), "q4", "q4", "a4", [])  # a stale request

    loaded = store.load(first)
    assert loaded is not None
    assert loaded.summary == "about q1"
    assert [t.question for t in loaded.turns] == ["q2", "q3", "q4"]
    untouched = store.load(other)
    assert untouched is not None and len(untouched.turns) == 1
