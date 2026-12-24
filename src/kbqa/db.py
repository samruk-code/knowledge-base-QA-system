"""Database connection and schema."""

from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

SCHEMA = Path(__file__).parents[2] / "scripts" / "db" / "schema.sql"


def connect(database_url: str) -> psycopg.Connection:
    """Open a connection. The `vector` extension must already exist (scripts/db/init.sql)."""
    conn = psycopg.connect(database_url, autocommit=True)
    register_vector(conn)
    return conn


def apply_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA.read_bytes())
