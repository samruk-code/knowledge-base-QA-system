"""Dense vector search."""

import psycopg
from pgvector import Vector
from psycopg.rows import class_row

from kbqa.models import SearchHit

# `<=>` is cosine distance. The visibility filter belongs here, never in the prompt.
QUERY = """
SELECT c.id AS chunk_id, c.chunk_index, c.content,
       1 - (c.embedding <=> %(q)s) AS score,
       d.source_path, d.title, d.url
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE d.visibility = ANY(%(visibility)s)
ORDER BY c.embedding <=> %(q)s
LIMIT %(top_k)s
"""


def search(
    conn: psycopg.Connection, query_vector: list[float], visibility: list[str], top_k: int = 5
) -> list[SearchHit]:
    with conn.cursor(row_factory=class_row(SearchHit)) as cursor:
        params = {"q": Vector(query_vector), "visibility": visibility, "top_k": top_k}
        return cursor.execute(QUERY, params).fetchall()
