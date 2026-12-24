from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest

from kbqa.chunking import fixed_size
from kbqa.config import get_settings
from kbqa.db import apply_schema, connect
from kbqa.embeddings import InputType
from kbqa.ingest import ingest_directory
from kbqa.report import report
from kbqa.search import NO_FILTERS, Filters, bm25_search, document_chunks
from kbqa.search import dense_search as search
from kbqa.sessions import Session, SessionStore
from kbqa.trace import render
from kbqa.tracestore import RequestRecord, TraceStore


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
    first = store.save(None, Session(), "q1", "q1", "a1", [1, 2], "ann")
    other = store.save(None, Session(), "other", "other", "a", [], "ann")
    store.save(first, Session(), "q2", "q2", "a2", [], "ann")

    loaded = store.load(first, "ann")
    assert loaded is not None
    assert [(t.question, t.answer) for t in loaded.turns] == [("q1", "a1"), ("q2", "a2")]
    assert store.load(uuid4(), "ann") is None
    assert store.load(first, "bob") is None
    assert store.load(first, "anonymous") is None

    summarized = Session("about q1", loaded.turns[0].id, loaded.turns[1:])
    store.save(first, summarized, "q3", "q3", "a3", [], "ann")
    store.save(first, Session(), "q4", "q4", "a4", [], "ann")  # a stale request

    loaded = store.load(first, "ann")
    assert loaded is not None
    assert loaded.summary == "about q1"
    assert [t.question for t in loaded.turns] == ["q2", "q3", "q4"]
    untouched = store.load(other, "ann")
    assert untouched is not None and len(untouched.turns) == 1


def test_internal_folder_is_hidden_from_public_callers(
    conn: psycopg.Connection, tmp_path: Path
) -> None:
    (tmp_path / "internal").mkdir()
    (tmp_path / "internal" / "margins.md").write_text("# Margins\n\nShipping margin is 40%.")
    (tmp_path / "shipping.md").write_text("# Shipping\n\nShipping costs $5.95.")
    chunker, embedder = fixed_size(1200, 200), FakeEmbedder()
    ingest_directory(conn, tmp_path, chunker, embedder)
    query = embedder.embed(["shipping margin"], "query")[0]
    everything = ["public", "internal"]

    for hits in (search(conn, query, ["public"]), bm25_search(conn, "shipping margin", ["public"])):
        assert [h.source_path for h in hits] == ["shipping.md"]
    assert document_chunks(conn, "internal/margins.md", ["public"]) == []
    assert document_chunks(conn, "internal/margins.md", everything) != []
    assert len(search(conn, query, everything)) == 2


def test_moving_a_file_into_internal_reingests_it(conn: psycopg.Connection, tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("# Notes\n\nShipping.")
    chunker, embedder = fixed_size(1200, 200), FakeEmbedder()
    ingest_directory(conn, tmp_path, chunker, embedder)
    (tmp_path / "internal").mkdir()
    (tmp_path / "notes.md").rename(tmp_path / "internal" / "notes.md")
    ingest_directory(conn, tmp_path, chunker, embedder)

    assert bm25_search(conn, "shipping", ["public"]) == []


def test_slow_queries_are_cancelled() -> None:
    with (
        connect(get_settings().database_url, 3, statement_timeout_ms=50) as conn,
        pytest.raises(psycopg.OperationalError),
    ):
        conn.execute("SELECT pg_sleep(1)")


def test_traces_feedback_report_and_purge(conn: psycopg.Connection) -> None:
    store = TraceStore(conn)
    record = RequestRecord(
        uuid4(),
        "ann",
        "pipeline",
        "q",
        status=200,
        latency_ms=120,
        abstained=False,
        degraded=["fallback_model"],
        config={"commit": "abc"},
        spans=[
            {"name": "model_call", "purpose": "answer", "at": 0.1, "seconds": 0.5},
            {"name": "tool_call", "tool": "search_documents", "at": 0.7},
            {"name": "outcome", "at": 0.9, "text": "mail a@b.com"},
        ],
    )
    store.save(record)

    loaded = store.load(record.id)
    assert loaded is not None
    assert loaded["spans"][-1]["text"] == "mail [redacted email]"
    assert "model_call" in render(loaded)

    assert not store.add_feedback(record.id, "bob", "up", None)
    assert not store.add_feedback(uuid4(), "ann", "up", None)
    assert store.add_feedback(record.id, "ann", "up", None)
    assert store.add_feedback(record.id, "ann", "down", "call (415) 555-2671")
    assert conn.execute("SELECT rating, comment FROM feedback").fetchall() == [
        ("down", "call [redacted phone number]")
    ]

    text = report(conn, timedelta(hours=1))
    for expected in ("pipeline", "model_call answer", "fallback_model", "search_documents", "down"):
        assert expected in text

    assert store.spent(timedelta(hours=24)) == 0.0

    assert store.purge(30) == 0
    conn.execute("UPDATE requests SET created_at = now() - interval '31 days'")
    assert store.purge(30) == 1
    assert conn.execute("SELECT count(*) FROM feedback").fetchone() == (0,)
