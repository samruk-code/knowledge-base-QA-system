"""HTTP API."""

import logging
from collections.abc import Iterator
from datetime import date
from functools import lru_cache
from typing import Annotated, Literal
from uuid import UUID

import anthropic
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from kbqa.auth import Principal, authenticate
from kbqa.config import Settings, get_settings
from kbqa.db import connect
from kbqa.embeddings import Embedder, LazyEmbedder, LocalEmbedder
from kbqa.generate import GenerationError
from kbqa.guardrails import has_control_characters
from kbqa.llm import Breakers, make_client
from kbqa.retrieval import Retriever, make_retriever
from kbqa.search import Filters
from kbqa.service import Services, respond
from kbqa.sessions import Session, SessionStore

MAX_BODY_BYTES = 16_000  # far above the longest valid request
UNAVAILABLE = "I'm having trouble searching right now, please try again."

logger = logging.getLogger("kbqa")
logger.setLevel(get_settings().log_level)
logging.basicConfig()


class LimitBody:
    """Refuse a large body before it is parsed, whatever its Content-Length claims."""

    def __init__(self, app: ASGIApp, limit: int) -> None:
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        messages: list[Message] = []
        size, more = 0, True
        while more:
            message = await receive()
            messages.append(message)
            size += len(message.get("body", b""))
            more = message.get("more_body", False)
            if size > self.limit:
                response = JSONResponse({"detail": "request too large"}, status_code=413)
                return await response(scope, receive, send)

        async def replay() -> Message:
            return messages.pop(0) if messages else await receive()

        await self.app(scope, replay, send)


app = FastAPI(title="Knowledge Base Q&A")
app.add_middleware(LimitBody, limit=MAX_BODY_BYTES)


@app.exception_handler(psycopg.OperationalError)
def database_unavailable(request: Request, error: psycopg.OperationalError) -> JSONResponse:
    logger.error("database unavailable", exc_info=error)
    return JSONResponse({"detail": UNAVAILABLE}, status_code=503, headers={"Retry-After": "10"})


class QueryRequest(BaseModel):
    # No `visibility` field: callers must not choose what they are allowed to see.
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    # Filters only narrow the search, so callers may choose them.
    doc_type: str | None = Field(default=None, max_length=50)
    updated_after: date | None = None
    updated_before: date | None = None
    mode: Literal["pipeline", "agent"] = "pipeline"
    # Omit to start a conversation. History is kept here, so callers cannot write it.
    session_id: UUID | None = None

    @field_validator("question")
    @classmethod
    def _readable(cls, question: str) -> str:
        if not question.strip() or has_control_characters(question):
            raise ValueError("the question is blank or has control characters")
        return question


class CitationOut(BaseModel):
    title: str
    url: str
    chunk_id: int
    cited_text: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    input_tokens: int
    output_tokens: int
    abstained: bool
    session_id: UUID
    confidence: Literal["high", "medium", "low"] | None = None  # agent mode only
    degraded: list[str] = []  # empty for a normal answer


def get_principal(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> Principal:
    principal = authenticate(x_api_key, settings.api_keys)
    if principal is None:
        raise HTTPException(status_code=401, detail="unknown API key")
    return principal


def get_connection(
    settings: Annotated[Settings, Depends(get_settings)],
) -> Iterator[psycopg.Connection]:
    with connect(
        settings.database_url,
        settings.db_connect_timeout_seconds,
        settings.db_statement_timeout_ms,
    ) as conn:
        yield conn


@lru_cache
def get_embedder() -> Embedder:
    model = get_settings().embedding_model
    return LazyEmbedder(model, lambda: LocalEmbedder(model))


@lru_cache
def get_retriever() -> Retriever:
    return make_retriever(get_settings(), get_embedder())


@lru_cache
def get_client() -> anthropic.Anthropic:
    return make_client(get_settings())


@lru_cache
def get_breakers() -> Breakers:
    settings = get_settings()
    return Breakers(settings.breaker_threshold, settings.breaker_reset_seconds)


def get_sessions(
    conn: Annotated[psycopg.Connection, Depends(get_connection)],
) -> SessionStore:
    return SessionStore(conn)


@app.post("/query")
def query(
    request: QueryRequest,
    # First, so that a bad key is refused before anything else is touched.
    principal: Annotated[Principal, Depends(get_principal)],
    settings: Annotated[Settings, Depends(get_settings)],
    conn: Annotated[psycopg.Connection, Depends(get_connection)],
    retriever: Annotated[Retriever, Depends(get_retriever)],
    client: Annotated[anthropic.Anthropic, Depends(get_client)],
    breakers: Annotated[Breakers, Depends(get_breakers)],
    sessions: Annotated[SessionStore, Depends(get_sessions)],
) -> QueryResponse:
    session = Session()
    if request.session_id:
        found = sessions.load(request.session_id, principal.id)
        if found is None:
            raise HTTPException(status_code=404, detail="unknown session")
        session = found

    try:
        reply = respond(
            Services(settings, client, retriever, breakers),
            conn,
            request.question,
            principal.visibility,
            session,
            Filters(request.doc_type, request.updated_after, request.updated_before),
            request.mode,
            request.top_k,
        )
    except (anthropic.APIError, GenerationError) as error:
        logger.error("answer generation failed", exc_info=True)
        raise HTTPException(status_code=502, detail="answer generation failed") from error

    # Saved only now, so that a failed request leaves no half turn behind.
    session_id = sessions.save(
        request.session_id,
        reply.session,
        reply.question,
        reply.standalone_question,
        reply.text,
        [hit.chunk_id for hit in reply.hits],
        principal.id,
    )
    return QueryResponse(
        answer=reply.text,
        citations=[CitationOut.model_validate(c, from_attributes=True) for c in reply.citations],
        input_tokens=reply.usage.input_tokens,
        output_tokens=reply.usage.output_tokens,
        abstained=reply.abstained,
        session_id=session_id,
        confidence=reply.confidence,
        degraded=reply.degraded,
    )
