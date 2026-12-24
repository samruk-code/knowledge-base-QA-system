"""One row per question, with its trace, and the feedback on it."""

import json
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Any, Literal
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from kbqa.guardrails import redact

Rating = Literal["up", "down"]


@dataclass
class RequestRecord:
    id: UUID
    principal: str
    mode: str
    question: str  # redacted
    status: int = 500  # until the request is known to have succeeded
    session_id: UUID | None = None
    answer: str | None = None
    degraded: list[str] = field(default_factory=list)
    abstained: bool | None = None
    latency_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    iterations: int = 0  # model calls of the agent loop
    tool_calls: int = 0
    config: dict[str, Any] = field(default_factory=dict)
    spans: list[dict[str, Any]] = field(default_factory=list)


def _clean(value: Any) -> Any:
    """Redact every string. Spans hold model inputs and text from documents."""
    if isinstance(value, str):
        return redact(value, record=False)
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(item) for item in value]
    return value


@dataclass(frozen=True)
class TraceStore:
    conn: psycopg.Connection

    def save(self, record: RequestRecord) -> None:
        values = asdict(record)
        values["config"] = Jsonb(record.config)
        values["spans"] = Jsonb(
            _clean(record.spans), dumps=lambda item: json.dumps(item, default=str)
        )
        columns = ", ".join(values)
        placeholders = ", ".join(f"%({name})s" for name in values)
        query = f"INSERT INTO requests ({columns}) VALUES ({placeholders})"
        self.conn.execute(query.encode(), values)

    def load(self, request_id: UUID) -> dict[str, Any] | None:
        with self.conn.cursor(row_factory=dict_row) as cursor:
            return cursor.execute("SELECT * FROM requests WHERE id = %s", (request_id,)).fetchone()

    def add_feedback(
        self, request_id: UUID, principal: str, rating: Rating, comment: str | None
    ) -> bool:
        """False if `principal` made no such request. A later rating replaces an earlier one."""
        row = self.conn.execute(
            """
            INSERT INTO feedback (request_id, rating, comment)
            SELECT id, %s, %s FROM requests WHERE id = %s AND principal = %s
            ON CONFLICT (request_id) DO UPDATE
                SET rating = EXCLUDED.rating, comment = EXCLUDED.comment, created_at = now()
            RETURNING request_id
            """,
            (rating, redact(comment, record=False) if comment else None, request_id, principal),
        ).fetchone()
        return row is not None

    def spent(self, window: timedelta) -> float:
        """Cost in US dollars of the questions asked within `window`."""
        row = self.conn.execute(
            "SELECT coalesce(sum(cost_usd), 0) FROM requests WHERE created_at > now() - %s",
            (window,),
        ).fetchone()
        assert row is not None
        return float(row[0])

    def purge(self, days: int) -> int:
        """Delete traces older than `days`, and their feedback."""
        cursor = self.conn.execute(
            "DELETE FROM requests WHERE created_at < now() - %s", (timedelta(days=days),)
        )
        return cursor.rowcount
