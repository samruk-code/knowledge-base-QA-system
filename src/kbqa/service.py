"""One question, from input checks to output checks. The API and the red-team eval share it."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import anthropic
import psycopg

from kbqa.agent.loop import Confidence, make_agent, run_agent
from kbqa.agent.usage import Tokens, Usage
from kbqa.condense import condense, trim
from kbqa.config import Settings
from kbqa.generate import Answer, Citation, generate
from kbqa.guardrails import BLOCKED, StreamRedactor, in_scope, redact
from kbqa.llm import Breakers, CircuitOpen, is_transient
from kbqa.models import SearchHit
from kbqa.observability import event
from kbqa.retrieval import Retriever
from kbqa.search import NO_FILTERS, Filters
from kbqa.sessions import Session

logger = logging.getLogger(__name__)

Mode = Literal["pipeline", "agent"]

# Values of `Reply.degraded`.
FALLBACK_MODEL = "fallback_model"
NO_GENERATION = "no_generation"
COST_CAP = "cost_cap"
AGENT_FALLBACK = "agent_fallback"

UNAVAILABLE = (
    "I can't write an answer right now. The passages cited below may help. "
    "For anything urgent, contact support@mansfashion.example."
)
PASSAGES_SHOWN = 3
PASSAGE_CHARS = 300


@dataclass(frozen=True)
class Services:
    settings: Settings
    client: anthropic.Anthropic
    retriever: Retriever
    breakers: Breakers


@dataclass(frozen=True)
class Reply:
    question: str  # as typed, with personal data removed
    standalone_question: str
    session: Session  # trimmed, ready to save
    text: str
    citations: list[Citation]
    abstained: bool
    confidence: Confidence | None
    hits: list[SearchHit]
    degraded: list[str]  # how this differs from a normal answer
    usage: Usage


# Told what is happening while a reply is made: {"type": "status", "message": ...},
# {"type": "token", "text": ...} or {"type": "reset"} (drop the tokens so far).
OnEvent = Callable[[dict[str, str]], None]

AGENT_STATUS = {
    "rewrite": "Planning the searches",
    "search_documents": "Searching the knowledge base",
    "filter_and_search": "Searching the knowledge base",
    "get_document_by_id": "Reading a document",
    "check_query_scope": "Checking the question",
}


def _generate(
    services: Services,
    question: str,
    hits: list[SearchHit],
    usage: Usage,
    degraded: list[str],
    on_event: OnEvent | None,
) -> Answer | None:
    """The first model that answers, or None if the service is failing for all of them."""
    settings = services.settings
    if not hits:  # no call is made, so it says nothing about the model's health
        return generate(services.client, settings.llm_model, question, hits)
    if usage.cost_usd >= settings.max_request_cost_usd:
        degraded.append(COST_CAP)
        return None
    models = dict.fromkeys(m for m in (settings.llm_model, settings.fallback_model) if m)
    streamed = False

    def stream_to(on_event: OnEvent) -> Callable[[str], None]:
        redactor = StreamRedactor()

        def on_text(piece: str) -> None:
            nonlocal streamed
            if text := redactor.feed(piece):
                if not streamed:
                    event("first_token")
                    streamed = True
                on_event({"type": "token", "text": text})

        return on_text

    for number, model in enumerate(models):
        if streamed and on_event:  # the last model stopped part way
            on_event({"type": "reset"})
            streamed = False
        options = {"on_text": stream_to(on_event)} if on_event else {}
        try:
            answer = services.breakers.get(model).call(
                lambda model=model, options=options: generate(
                    services.client, model, question, hits, **options
                )
            )
        except CircuitOpen:
            logger.warning("circuit open for %s", model)
            event("circuit_open", model=model)
            continue
        except anthropic.APIError as error:
            if not is_transient(error):
                raise
            logger.warning("%s failed", model, exc_info=True)
            continue
        if answer.model:
            usage.add(answer.model, Tokens(answer.input_tokens, answer.output_tokens))
        if number:
            degraded.append(FALLBACK_MODEL)
        return answer
    return None


def respond(
    services: Services,
    conn: psycopg.Connection,
    question: str,
    visibility: list[str],
    session: Session | None = None,
    filters: Filters = NO_FILTERS,
    mode: Mode = "pipeline",
    top_k: int = 5,
    usage: Usage | None = None,
    on_event: OnEvent | None = None,
) -> Reply:
    """Raises `anthropic.APIError` for a request of ours that the API rejects,
    `GenerationError` if the model does not finish, and `psycopg.OperationalError` if the
    database is unavailable."""
    settings, client = services.settings, services.client
    session = session or Session()
    usage = Usage() if usage is None else usage  # passed in to be kept if this fails
    degraded: list[str] = []
    # Before anything reads it, so that personal data is not searched, logged or stored.
    question = redact(question)

    standalone = question

    def status(message: str) -> None:
        if on_event:
            on_event({"type": "status", "message": message})

    def affordable() -> bool:
        return usage.cost_usd < settings.max_request_cost_usd

    if (session.turns or session.summary) and affordable():
        status("Reading the conversation")
        session = trim(
            client,
            settings.small_model,
            session,
            usage,
            settings.history_keep_turns,
            settings.history_max_chars,
        )
        standalone = condense(
            client, settings.small_model, session.history(), question, usage, session.summary
        )
        event("standalone_question", question=standalone)

    def reply(
        text: str,
        citations: list[Citation],
        abstained: bool,
        hits: list[SearchHit],
        confidence: Confidence | None = None,
    ) -> Reply:
        event(
            "outcome",
            abstained=abstained,
            degraded=degraded,
            confidence=confidence,
            cited=[c.chunk_id for c in citations],
        )
        return Reply(
            question,
            standalone,
            session,
            redact(text),
            [replace(c, cited_text=redact(c.cited_text)) for c in citations],
            abstained,
            confidence,
            hits,
            list(dict.fromkeys(degraded)),
            usage,
        )

    if (
        settings.scope_check
        and affordable()
        and not in_scope(client, settings.small_model, standalone, usage)
    ):
        event("blocked")
        return reply(BLOCKED, [], True, [])

    if mode == "agent":  # `top_k` is the agent's own choice there
        agent = make_agent(settings, client, services.retriever, services.breakers)
        # What is left of the cap after rewriting and the scope check.
        agent = replace(agent, cost_budget_usd=settings.max_request_cost_usd - usage.cost_usd)

        def on_step(tool: str) -> None:
            if tool in AGENT_STATUS:
                status(AGENT_STATUS[tool])

        status("Thinking about the question")
        try:
            result = run_agent(agent, conn, standalone, visibility, filters, on_step)
        except CircuitOpen:
            logger.warning("circuit open for %s", agent.model)
        except anthropic.APIError as error:
            if not is_transient(error):
                raise
            logger.warning("the agent failed", exc_info=True)
        else:
            usage.merge(result.usage)
            degraded += result.degraded
            if result.stop == "answered":
                return reply(
                    result.text,
                    result.citations,
                    result.abstained,
                    result.hits,
                    result.confidence,
                )
            if result.stop == "cost_budget":
                degraded.append(COST_CAP)
        # A budget that ran out says nothing about what the knowledge base holds.
        degraded.append(AGENT_FALLBACK)

    status("Searching the knowledge base")
    hits = services.retriever.retrieve(
        conn, standalone, visibility=visibility, top_k=top_k, filters=filters, degraded=degraded
    )
    status("Writing the answer")
    answer = _generate(services, standalone, hits, usage, degraded, on_event)
    if answer is None:
        degraded.append(NO_GENERATION)
        passages = [
            Citation(h.title, h.url, h.chunk_id, redact(h.content)[:PASSAGE_CHARS])
            for h in hits[:PASSAGES_SHOWN]
        ]
        return reply(UNAVAILABLE, passages, False, hits)
    return reply(answer.text, answer.citations, answer.abstained, hits)
