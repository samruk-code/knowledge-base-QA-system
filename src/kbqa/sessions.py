"""Conversation history in Postgres.

Only the principal that started a session can continue it. Anonymous callers share one
principal, so among them the id is the only secret.
"""

from dataclasses import dataclass, field
from uuid import UUID

import psycopg

from kbqa.models import Turn


@dataclass(frozen=True)
class Exchange:
    id: int
    question: str
    answer: str


@dataclass(frozen=True)
class Session:
    summary: str = ""  # of the exchanges up to `summarized_up_to`
    summarized_up_to: int = 0
    turns: list[Exchange] = field(default_factory=list)  # those after it, oldest first

    def history(self) -> list[Turn]:
        messages = []
        for turn in self.turns:
            messages += [Turn("user", turn.question), Turn("assistant", turn.answer)]
        return messages


@dataclass(frozen=True)
class SessionStore:
    conn: psycopg.Connection

    def load(self, session_id: UUID, owner: str) -> Session | None:
        """None for a missing session and for another principal's."""
        row = self.conn.execute(
            "SELECT summary, summarized_up_to FROM sessions WHERE id = %s AND owner = %s",
            (session_id, owner),
        ).fetchone()
        if row is None:
            return None
        turns = self.conn.execute(
            "SELECT id, question, answer FROM turns WHERE session_id = %s AND id > %s ORDER BY id",
            (session_id, row[1]),
        ).fetchall()
        return Session(row[0], row[1], [Exchange(*turn) for turn in turns])

    def save(
        self,
        session_id: UUID | None,
        session: Session,
        question: str,
        standalone_question: str,
        answer: str,
        chunk_ids: list[int],
        owner: str,
    ) -> UUID:
        """Add one exchange and the session's summary, creating the session if it is new."""
        with self.conn.transaction():
            if session_id is None:
                row = self.conn.execute(
                    "INSERT INTO sessions (owner) VALUES (%s) RETURNING id", (owner,)
                ).fetchone()
                assert row is not None
                session_id = row[0]
            else:
                # A slower, older request must not roll the summary back.
                self.conn.execute(
                    "UPDATE sessions SET summary = %s, summarized_up_to = %s "
                    "WHERE id = %s AND summarized_up_to < %s",
                    (
                        session.summary,
                        session.summarized_up_to,
                        session_id,
                        session.summarized_up_to,
                    ),
                )
            self.conn.execute(
                "INSERT INTO turns (session_id, question, standalone_question, answer, chunk_ids) "
                "VALUES (%s, %s, %s, %s, %s)",
                (session_id, question, standalone_question, answer, chunk_ids),
            )
        assert session_id is not None
        return session_id
