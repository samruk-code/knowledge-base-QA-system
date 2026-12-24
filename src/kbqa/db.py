"""Database connection and schema."""

import time
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector

SCHEMA = Path(__file__).parents[2] / "scripts" / "db" / "schema.sql"


RETRY_DELAY_SECONDS = 0.2


def _open(database_url: str, **options: Any) -> psycopg.Connection:
    try:
        return psycopg.connect(database_url, autocommit=True, **options)
    except psycopg.OperationalError:
        time.sleep(RETRY_DELAY_SECONDS)
        return psycopg.connect(database_url, autocommit=True, **options)


def connect(
    database_url: str,
    connect_timeout: int | None = None,
    statement_timeout_ms: int | None = None,
) -> psycopg.Connection:
    """Open a connection, trying twice. The `vector` extension must already exist
    (scripts/db/init.sql)."""
    options: dict[str, Any] = {}
    if connect_timeout:
        options["connect_timeout"] = connect_timeout
    if statement_timeout_ms:
        options["options"] = f"-c statement_timeout={statement_timeout_ms}"
    conn = _open(database_url, **options)
    register_vector(conn)
    return conn


def apply_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA.read_bytes())
