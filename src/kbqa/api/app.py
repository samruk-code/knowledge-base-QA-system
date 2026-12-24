"""HTTP API."""

import logging
from collections.abc import Iterator
from datetime import date
from functools import lru_cache
from typing import Annotated, Literal
from uuid import UUID

import anthropic
import psycopg
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from kbqa.agent.loop import make_agent, run_agent
from kbqa.agent.usage import Usage
from kbqa.condense import condense, trim
from kbqa.config import Settings, get_settings
from kbqa.db import connect
from kbqa.embeddings import Embedder, LocalEmbedder
from kbqa.generate import GenerationError, generate
from kbqa.retrieval import Retriever, make_retriever
from kbqa.search import Filters
from kbqa.sessions import Session, SessionStore

logging.getLogger("kbqa").setLevel(get_settings().log_level)
logging.basicConfig()

app = FastAPI(title="Knowledge Base Q&A")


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


def get_connection(
    settings: Annotated[Settings, Depends(get_settings)],
) -> Iterator[psycopg.Connection]:
    with connect(settings.database_url) as conn:
        yield conn


@lru_cache
def get_embedder() -> Embedder:
    return LocalEmbedder(get_settings().embedding_model)


@lru_cache
def get_retriever() -> Retriever:
    return make_retriever(get_settings(), get_embedder())


@lru_cache
def get_client() -> anthropic.Anthropic:
    # None lets the SDK use an `ant auth login` sign-in.
    api_key = get_settings().anthropic_api_key.get_secret_value() or None
    return anthropic.Anthropic(api_key=api_key)


def get_sessions(
    conn: Annotated[psycopg.Connection, Depends(get_connection)],
) -> SessionStore:
    return SessionStore(conn)


@app.post("/query")
def query(
    request: QueryRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    conn: Annotated[psycopg.Connection, Depends(get_connection)],
    retriever: Annotated[Retriever, Depends(get_retriever)],
    client: Annotated[anthropic.Anthropic, Depends(get_client)],
    sessions: Annotated[SessionStore, Depends(get_sessions)],
) -> QueryResponse:
    session = Session()
    if request.session_id:
        found = sessions.load(request.session_id)
        if found is None:
            raise HTTPException(status_code=404, detail="unknown session")
        session = found

    usage = Usage()  # of rewriting and summarizing, on top of the answer's own
    question = request.question
    if session.turns or session.summary:
        session = trim(
            client,
            settings.small_model,
            session,
            usage,
            settings.history_keep_turns,
            settings.history_max_chars,
        )
        question = condense(
            client, settings.small_model, session.history(), question, usage, session.summary
        )

    filters = Filters(request.doc_type, request.updated_after, request.updated_before)
    confidence = None
    if request.mode == "agent":  # `top_k` is the agent's own choice there
        try:
            result = run_agent(
                make_agent(settings, client, retriever),
                conn,
                question,
                visibility=["public"],
                filters=filters,
            )
        except (anthropic.APIError, GenerationError) as error:
            raise HTTPException(status_code=502, detail="answer generation failed") from error
        text, citations, abstained = result.text, result.citations, result.abstained
        input_tokens, output_tokens = result.usage.input_tokens, result.usage.output_tokens
        confidence, hits = result.confidence, result.hits
    else:
        hits = retriever.retrieve(
            conn, question, visibility=["public"], top_k=request.top_k, filters=filters
        )
        try:
            answer = generate(client, settings.llm_model, question, hits)
        except (anthropic.APIError, GenerationError) as error:
            raise HTTPException(status_code=502, detail="answer generation failed") from error
        text, citations, abstained = answer.text, answer.citations, answer.abstained
        input_tokens, output_tokens = answer.input_tokens, answer.output_tokens

    # Saved only now, so that a failed request leaves no half turn behind.
    session_id = sessions.save(
        request.session_id,
        session,
        request.question,
        question,
        text,
        [hit.chunk_id for hit in hits],
    )
    return QueryResponse(
        answer=text,
        citations=[CitationOut.model_validate(c, from_attributes=True) for c in citations],
        input_tokens=input_tokens + usage.input_tokens,
        output_tokens=output_tokens + usage.output_tokens,
        abstained=abstained,
        session_id=session_id,
        confidence=confidence,
    )
