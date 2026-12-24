"""Dense and BM25 search, and the fusion of their rankings."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date

import psycopg
from pgvector import Vector
from psycopg.rows import class_row

from kbqa.models import SearchHit


@dataclass(frozen=True)
class Filters:
    """Optional metadata filters. They only narrow what `visibility` already allows."""

    doc_type: str | None = None
    updated_after: date | None = None  # inclusive
    updated_before: date | None = None  # inclusive


NO_FILTERS = Filters()


# Every search reads from this. Visibility and filters belong here, never in the prompt.
ALLOWED = """
SELECT c.id AS chunk_id, c.chunk_index, c.content, c.context, c.embedding, c.tsv,
       d.source_path, d.title, d.url, d.last_updated
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE d.visibility = ANY(%(visibility)s)
  AND (%(doc_type)s::text IS NULL OR d.doc_type = %(doc_type)s)
  AND (%(updated_after)s::date IS NULL OR d.last_updated >= %(updated_after)s)
  AND (%(updated_before)s::date IS NULL OR d.last_updated <= %(updated_before)s)
"""

# `<=>` is cosine distance.
DENSE = f"""
WITH allowed AS ({ALLOWED})
SELECT chunk_id, chunk_index, content, 1 - (embedding <=> %(vector)s) AS score,
       source_path, title, url, context,
       last_updated
FROM allowed
ORDER BY embedding <=> %(vector)s, chunk_id
LIMIT %(top_k)s
"""

# Okapi BM25 (k1 = 1.2, b = 0.75). Postgres's ts_rank has no inverse document frequency, so it
# is computed here. Term statistics cover only allowed chunks, so hidden text cannot affect
# the scores. This scans every allowed chunk: fine for thousands, not for millions.
BM25 = f"""
WITH allowed AS ({ALLOWED}),
terms AS (
    SELECT a.chunk_id, t.lexeme, cardinality(t.positions) AS tf
    FROM allowed a CROSS JOIN LATERAL unnest(a.tsv) AS t
),
lengths AS (SELECT chunk_id, sum(tf) AS length FROM terms GROUP BY chunk_id),
corpus AS (SELECT count(*) AS n, avg(length) AS mean_length FROM lengths),
wanted AS (SELECT lexeme FROM unnest(to_tsvector('english', %(text)s))),
idf AS (
    SELECT t.lexeme, ln(1 + (c.n - count(*) + 0.5) / (count(*) + 0.5)) AS weight
    FROM terms t JOIN wanted USING (lexeme) CROSS JOIN corpus c
    GROUP BY t.lexeme, c.n
),
scores AS (
    SELECT t.chunk_id,
           sum(i.weight * t.tf * 2.2
               / (t.tf + 1.2 * (0.25 + 0.75 * l.length / c.mean_length))) AS score
    FROM terms t JOIN idf i USING (lexeme) JOIN lengths l USING (chunk_id) CROSS JOIN corpus c
    GROUP BY t.chunk_id
)
SELECT chunk_id, chunk_index, content, score::float8 AS score, source_path, title, url, context,
       last_updated
FROM scores JOIN allowed USING (chunk_id)
ORDER BY score DESC, chunk_id
LIMIT %(top_k)s
"""


def _run(
    conn: psycopg.Connection,
    query: str,
    visibility: list[str],
    top_k: int,
    filters: Filters,
    **params: object,
) -> list[SearchHit]:
    params |= {"visibility": visibility, "top_k": top_k, **vars(filters)}
    with conn.cursor(row_factory=class_row(SearchHit)) as cursor:
        return cursor.execute(query.encode(), params).fetchall()


def dense_search(
    conn: psycopg.Connection,
    query_vector: list[float],
    visibility: list[str],
    top_k: int = 5,
    filters: Filters = NO_FILTERS,
) -> list[SearchHit]:
    return _run(conn, DENSE, visibility, top_k, filters, vector=Vector(query_vector))


def bm25_search(
    conn: psycopg.Connection,
    text: str,
    visibility: list[str],
    top_k: int = 5,
    filters: Filters = NO_FILTERS,
) -> list[SearchHit]:
    """Chunks sharing at least one term with `text`."""
    return _run(conn, BM25, visibility, top_k, filters, text=text)


DOCUMENT = f"""
WITH allowed AS ({ALLOWED})
SELECT chunk_id, chunk_index, content, 1.0::float8 AS score, source_path, title, url, context,
       last_updated
FROM allowed
WHERE source_path = %(source_path)s
ORDER BY chunk_index
LIMIT %(top_k)s
"""


def document_chunks(
    conn: psycopg.Connection,
    source_path: str,
    visibility: list[str],
    filters: Filters = NO_FILTERS,
) -> list[SearchHit]:
    """All chunks of one document in order, or none if the caller may not see it."""
    return _run(conn, DOCUMENT, visibility, 1000, filters, source_path=source_path)


def reciprocal_rank_fusion(rankings: Sequence[list[SearchHit]], k: int = 60) -> list[SearchHit]:
    """Merge rankings by rank alone, so their score scales do not need to be comparable."""
    scores: dict[int, float] = {}
    hits: dict[int, SearchHit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1 / (k + rank)
            hits[hit.chunk_id] = hit
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [replace(hits[chunk_id], score=scores[chunk_id]) for chunk_id in ordered]
