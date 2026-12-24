"""Load, chunk, embed and store a directory of documents. Safe to run repeatedly."""

import hashlib
import json
from pathlib import Path

import psycopg
from pgvector import Vector

from kbqa.chunking import Chunker
from kbqa.contextualize import Contextualizer
from kbqa.embeddings import Embedder
from kbqa.loaders import load_directory
from kbqa.models import Document, indexed_text


def _content_hash(models: list[str], document: Document, chunks: list[str]) -> str:
    parts = [
        *models,
        document.title,
        document.url,
        document.doc_type,
        str(document.last_updated),
        document.visibility,
        chunks,
    ]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def ingest_directory(
    conn: psycopg.Connection,
    root: Path,
    chunker: Chunker,
    embedder: Embedder,
    contextualizer: Contextualizer | None = None,
) -> int:
    """Return the number of documents written. Documents whose files are gone are deleted."""
    documents = load_directory(root)
    if not documents:
        raise ValueError(f"no documents found in {root}")

    written = 0
    for document in documents:
        chunks = chunker(document.text)
        models = [embedder.model] + ([contextualizer.name] if contextualizer else [])
        content_hash = _content_hash(models, document, chunks)
        stored = conn.execute(
            "SELECT content_hash FROM documents WHERE source_path = %s", (document.source_path,)
        ).fetchone()
        if stored and stored[0] == content_hash:
            continue

        # Both are slow, so they run outside the transaction.
        contexts = contextualizer(document.text, chunks) if contextualizer else [""] * len(chunks)
        texts = [indexed_text(*pair) for pair in zip(contexts, chunks, strict=True)]
        vectors = embedder.embed(texts, "document")
        with conn.transaction():
            conn.execute("DELETE FROM documents WHERE source_path = %s", (document.source_path,))
            row = conn.execute(
                """
                INSERT INTO documents
                    (source_path, title, url, doc_type, last_updated, content_hash, visibility)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    document.source_path,
                    document.title,
                    document.url,
                    document.doc_type,
                    document.last_updated,
                    content_hash,
                    document.visibility,
                ),
            ).fetchone()
            assert row is not None
            conn.cursor().executemany(
                "INSERT INTO chunks (document_id, chunk_index, content, context, embedding) "
                "VALUES (%s, %s, %s, %s, %s)",
                [
                    (row[0], index, content, context, Vector(vector))
                    for index, (content, context, vector) in enumerate(
                        zip(chunks, contexts, vectors, strict=True)
                    )
                ],
            )
        written += 1

    conn.execute(
        "DELETE FROM documents WHERE NOT (source_path = ANY(%s))",
        ([d.source_path for d in documents],),
    )
    return written
