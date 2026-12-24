"""HTTP API."""

import contextlib
import hashlib
import hmac
import json
import logging
import subprocess
from collections.abc import Callable, Iterator
from contextvars import copy_context
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

import anthropic
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from kbqa.agent.loop import REWRITE_SYSTEM
from kbqa.agent.loop import SYSTEM as AGENT_SYSTEM
from kbqa.agent.usage import Usage
from kbqa.auth import ANONYMOUS, Principal, authenticate
from kbqa.condense import CONDENSE_SYSTEM, SUMMARY_SYSTEM
from kbqa.config import Settings, get_settings
from kbqa.db import connect
from kbqa.embeddings import Embedder, LazyEmbedder, LocalEmbedder
from kbqa.generate import SYSTEM, GenerationError
from kbqa.guardrails import SCOPE_SYSTEM, has_control_characters, redact
from kbqa.llm import Breakers, make_client
from kbqa.observability import JsonFormatter, RequestId, Trace, request_id, tracing
from kbqa.pricing import PRICES
from kbqa.ratelimit import Limits
from kbqa.retrieval import Retriever, make_retriever
from kbqa.search import Filters
from kbqa.service import OnEvent, Reply, Services, respond
from kbqa.sessions import Session, SessionStore
from kbqa.tracestore import Rating, RequestRecord, TraceStore

MAX_BODY_BYTES = 16_000  # far above the longest valid request
UNAVAILABLE = "I'm having trouble searching right now, please try again."

_handler = logging.StreamHandler()
_handler.setFormatter(JsonFormatter(lambda text: redact(text, record=False)))
logging.basicConfig(handlers=[_handler])
logger = logging.getLogger("kbqa")
logger.setLevel(get_settings().log_level)


def _check_prices(settings: Settings) -> None:
    """A model without a price could not be held to the cost cap."""
    models = (
        settings.llm_model,
        settings.fallback_model,
        settings.agent_model,
        settings.small_model,
    )
    unpriced = sorted({m for m in models if m and m not in PRICES})
    if unpriced:
        raise ValueError(f"add a price to kbqa/pricing.py for: {', '.join(unpriced)}")


_check_prices(get_settings())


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
app.add_middleware(RequestId)  # added last, so it runs first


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
    chunk_text: str = ""  # the whole source chunk, with personal data removed
    last_updated: date | None = None


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    input_tokens: int
    output_tokens: int
    abstained: bool
    session_id: UUID
    confidence: Literal["high", "medium", "low"] | None = None  # agent mode only
    degraded: list[str] = []  # empty for a normal answer
    request_id: UUID  # for feedback, and to find the trace


class FeedbackRequest(BaseModel):
    request_id: UUID
    rating: Rating
    comment: str | None = Field(default=None, max_length=1000)

    @field_validator("comment")
    @classmethod
    def _readable(cls, comment: str | None) -> str | None:
        if comment and has_control_characters(comment):
            raise ValueError("the comment has control characters")
        return comment


@lru_cache
def get_limits() -> Limits:
    settings = get_settings()
    return Limits(
        settings.rate_limit_per_minute,
        settings.auth_failures_per_minute,
        settings.max_concurrent_requests,
    )


def _address(request: Request, settings: Settings) -> str:
    secret = settings.proxy_secret.get_secret_value()
    sent = request.headers.get("x-proxy-secret")
    visitor = request.headers.get("x-client-address")
    if secret and sent and visitor and hmac.compare_digest(sent.encode(), secret.encode()):
        return visitor[:64]
    return request.client.host if request.client else "unknown"


def _too_many(wait: int) -> HTTPException:
    return HTTPException(429, "too many requests", headers={"Retry-After": str(wait)})


def get_principal(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    limits: Annotated[Limits, Depends(get_limits)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> Principal:
    """Who is asking, if they have not asked too often."""
    address = _address(request, settings)
    if x_api_key is not None and (wait := limits.auth_failures.wait(address, take=False)):
        raise _too_many(wait)  # even a right key, or guessing could go on
    principal = authenticate(x_api_key, settings.api_keys)
    if principal is None:
        limits.auth_failures.wait(address)
        raise HTTPException(status_code=401, detail="unknown API key")
    key = f"{ANONYMOUS}:{address}" if principal.id == ANONYMOUS else principal.id
    if wait := limits.requests.wait(key):
        raise _too_many(wait)
    return principal


def get_slot(limits: Annotated[Limits, Depends(get_limits)]) -> Iterator[None]:
    """Refuse at once when busy, rather than queue behind the local models."""
    if not limits.slots.acquire(blocking=False):
        raise _too_many(1)
    try:
        yield
    finally:
        limits.slots.release()


DAILY_LIMIT = "The daily limit of this demo is used up. Please try again tomorrow."


def check_budget(settings: Settings, conn: psycopg.Connection) -> None:
    """Soft: questions already running can take the total somewhat past the limit."""
    limit = settings.max_daily_cost_usd
    if limit and TraceStore(conn).spent(timedelta(hours=24)) >= limit:
        raise HTTPException(429, DAILY_LIMIT, headers={"Retry-After": "3600"})


def get_budget(
    settings: Annotated[Settings, Depends(get_settings)],
) -> Callable[[psycopg.Connection], None]:
    return lambda conn: check_budget(settings, conn)


Connect = Callable[[], contextlib.AbstractContextManager[psycopg.Connection]]


def get_connector(settings: Annotated[Settings, Depends(get_settings)]) -> Connect:
    """For work that outlives the request's handler, such as a streamed answer."""
    return lambda: connect(
        settings.database_url,
        settings.db_connect_timeout_seconds,
        settings.db_statement_timeout_ms,
    )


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


def get_store() -> Callable[[psycopg.Connection], SessionStore]:
    return SessionStore


@lru_cache
def _commit() -> str:
    try:
        result = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except OSError, subprocess.TimeoutExpired:
        return ""
    return result.stdout.strip()


PROMPT_HASHES = {
    name: hashlib.sha256(prompt.encode()).hexdigest()[:12]
    for name, prompt in (
        ("answer", SYSTEM),
        ("agent", AGENT_SYSTEM),
        ("agent_rewrite", REWRITE_SYSTEM),
        ("condense", CONDENSE_SYSTEM),
        ("summary", SUMMARY_SYSTEM),
        ("scope", SCOPE_SYSTEM),
    )
}


def _config(settings: Settings) -> dict[str, object]:
    return {
        "commit": settings.commit or _commit(),
        "llm_model": settings.llm_model,
        "fallback_model": settings.fallback_model,
        "agent_model": settings.agent_model,
        "small_model": settings.small_model,
        "embedding_model": settings.embedding_model,
        "retrieval_mode": settings.retrieval_mode,
        "scope_check": settings.scope_check,
        "prompts": PROMPT_HASHES,
    }


class Recorder:
    """Writes traces on its own connection, so that a failed request still leaves one."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def save(self, record: RequestRecord) -> None:
        """Never raises: a lost trace must not lose the answer."""
        try:
            with connect(
                self.settings.database_url,
                self.settings.db_connect_timeout_seconds,
                self.settings.db_statement_timeout_ms,
            ) as conn:
                TraceStore(conn).save(record)
        except Exception:
            logger.error("could not save the trace", exc_info=True)


def get_recorder(settings: Annotated[Settings, Depends(get_settings)]) -> Recorder:
    return Recorder(settings)


def _finish(record: RequestRecord, trace: Trace, usage: Usage) -> None:
    record.latency_ms = round(trace.elapsed() * 1000)
    record.input_tokens, record.output_tokens = usage.input_tokens, usage.output_tokens
    record.cache_read_tokens, record.cost_usd = usage.cache_read_tokens, usage.cost_usd
    record.spans = trace.spans
    record.iterations = sum(s.get("purpose") == "agent" for s in trace.spans)
    record.tool_calls = sum(s["name"] == "tool_call" for s in trace.spans)
    logger.info(
        "request status=%s latency_ms=%s cost_usd=%.6f degraded=%s",
        record.status,
        record.latency_ms,
        record.cost_usd,
        record.degraded,
    )


@dataclass(frozen=True)
class Deps:
    """What answering a question needs, apart from a database connection."""

    settings: Settings
    retriever: Retriever
    client: anthropic.Anthropic
    breakers: Breakers
    recorder: Recorder


def get_deps(
    settings: Annotated[Settings, Depends(get_settings)],
    retriever: Annotated[Retriever, Depends(get_retriever)],
    client: Annotated[anthropic.Anthropic, Depends(get_client)],
    breakers: Annotated[Breakers, Depends(get_breakers)],
    recorder: Annotated[Recorder, Depends(get_recorder)],
) -> Deps:
    return Deps(settings, retriever, client, breakers, recorder)


def _load_session(sessions: SessionStore, session_id: UUID | None, principal: Principal) -> Session:
    if session_id is None:
        return Session()
    session = sessions.load(session_id, principal.id)
    if session is None:
        raise HTTPException(status_code=404, detail="unknown session")
    return session


def _response(reply: Reply, usage: Usage, session_id: UUID, identifier: UUID) -> QueryResponse:
    hits = {hit.chunk_id: hit for hit in reply.hits}
    citations = [
        CitationOut(
            title=c.title,
            url=c.url,
            chunk_id=c.chunk_id,
            cited_text=c.cited_text,
            chunk_text=redact(hits[c.chunk_id].content, record=False) if c.chunk_id in hits else "",
            last_updated=hits[c.chunk_id].last_updated if c.chunk_id in hits else None,
        )
        for c in reply.citations
    ]
    return QueryResponse(
        answer=reply.text,
        citations=citations,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        abstained=reply.abstained,
        session_id=session_id,
        confidence=reply.confidence,
        degraded=reply.degraded,
        request_id=identifier,
    )


def answer_question(
    request: QueryRequest,
    principal: Principal,
    deps: Deps,
    conn: psycopg.Connection,
    sessions: SessionStore,
    on_event: OnEvent | None = None,
) -> QueryResponse:
    """Answer, save the turn and leave a trace, whether it succeeds or not."""
    identifier = UUID(request_id() or str(uuid4()))
    record = RequestRecord(
        identifier,
        principal.id,
        request.mode,
        redact(request.question, record=False),
        session_id=request.session_id,
        config=_config(deps.settings),
    )
    usage = Usage()
    with tracing() as trace:
        try:
            session = _load_session(sessions, request.session_id, principal)
            try:
                reply = respond(
                    Services(deps.settings, deps.client, deps.retriever, deps.breakers),
                    conn,
                    request.question,
                    principal.visibility,
                    session,
                    Filters(request.doc_type, request.updated_after, request.updated_before),
                    request.mode,
                    request.top_k,
                    usage,
                    on_event,
                )
            except (anthropic.APIError, GenerationError) as error:
                logger.error("answer generation failed", exc_info=True)
                raise HTTPException(status_code=502, detail="answer generation failed") from error
            record.answer, record.abstained = reply.text, reply.abstained
            record.degraded = reply.degraded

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
            record.session_id = session_id
            record.status = 200
        except HTTPException as error:
            record.status = error.status_code
            raise
        except psycopg.OperationalError:
            record.status = 503
            raise
        finally:
            _finish(record, trace, usage)
            deps.recorder.save(record)
    return _response(reply, usage, session_id, identifier)


@app.post("/query")
def query(
    request: QueryRequest,
    # First, so that a bad key is refused before anything else is touched.
    principal: Annotated[Principal, Depends(get_principal)],
    _slot: Annotated[None, Depends(get_slot)],
    conn: Annotated[psycopg.Connection, Depends(get_connection)],
    budget: Annotated[Callable[[psycopg.Connection], None], Depends(get_budget)],
    deps: Annotated[Deps, Depends(get_deps)],
    sessions: Annotated[SessionStore, Depends(get_sessions)],
) -> QueryResponse:
    budget(conn)
    return answer_question(request, principal, deps, conn, sessions)


def _line(event: dict[str, Any]) -> str:
    return json.dumps(event) + "\n"


@app.post("/query/stream")
def query_stream(
    request: QueryRequest,
    principal: Annotated[Principal, Depends(get_principal)],
    limits: Annotated[Limits, Depends(get_limits)],
    budget: Annotated[Callable[[psycopg.Connection], None], Depends(get_budget)],
    connector: Annotated[Connect, Depends(get_connector)],
    deps: Annotated[Deps, Depends(get_deps)],
    make_sessions: Annotated[Callable[[psycopg.Connection], SessionStore], Depends(get_store)],
) -> StreamingResponse:
    """One JSON object per line: `status`, `token` and `reset` events, then `final` with the
    checked response, or `error`. The tokens are unchecked apart from redaction, so a client
    must replace them with the final answer."""
    # Refusals that have a status code are made before the stream starts.
    with connector() as conn:
        budget(conn)
        _load_session(make_sessions(conn), request.session_id, principal)
    if not limits.slots.acquire(blocking=False):
        raise _too_many(1)

    events: Queue[Any] = Queue()

    def work() -> None:
        try:
            with connector() as conn:
                response = answer_question(
                    request, principal, deps, conn, make_sessions(conn), events.put
                )
            events.put({"type": "final", "response": response.model_dump(mode="json")})
        except HTTPException as error:
            events.put({"type": "error", "status": error.status_code, "detail": error.detail})
        except psycopg.OperationalError:
            logger.error("database unavailable", exc_info=True)
            events.put({"type": "error", "status": 503, "detail": UNAVAILABLE})
        except Exception:
            logger.error("streaming failed", exc_info=True)
            events.put({"type": "error", "status": 500, "detail": "something went wrong"})
        finally:
            limits.slots.release()
            events.put(None)

    # A thread of its own, so that a client that leaves does not lose the turn or the trace.
    Thread(target=copy_context().run, args=(work,), daemon=True).start()
    return StreamingResponse(
        (_line(e) for e in iter(events.get, None)), media_type="application/x-ndjson"
    )


@app.get("/health")
def health(
    conn: Annotated[psycopg.Connection, Depends(get_connection)],
) -> dict[str, str]:
    conn.execute("SELECT 1")
    return {"status": "ok"}


@app.post("/feedback", status_code=204)
def feedback(
    request: FeedbackRequest,
    principal: Annotated[Principal, Depends(get_principal)],
    conn: Annotated[psycopg.Connection, Depends(get_connection)],
) -> Response:
    store = TraceStore(conn)
    if not store.add_feedback(request.request_id, principal.id, request.rating, request.comment):
        raise HTTPException(status_code=404, detail="unknown request")
    return Response(status_code=204)
