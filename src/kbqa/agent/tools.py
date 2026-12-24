"""The agent's tools: their schemas and what they run.

Visibility is fixed by the caller of `Toolbox` and is in no schema, so the model cannot choose it.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import anthropic
import psycopg
from anthropic import transform_schema
from anthropic.types.beta import BetaToolParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from kbqa.agent.usage import Usage
from kbqa.llm import SMALL_MODEL_TIMEOUT_SECONDS
from kbqa.models import SearchHit
from kbqa.observability import span
from kbqa.retrieval import Retriever
from kbqa.search import NO_FILTERS, Filters, document_chunks

MAX_TOP_K = 10
MAX_DOCUMENT_CHUNKS = 20

SCOPE_SYSTEM = """You decide whether a customer question could be answered from the knowledge \
base of the menswear retailer Man's Fashion. It holds the store policies (shipping, returns, \
warranty, payment, rewards, gift cards, privacy, support, sales) and the product catalog \
(prices, materials, care, sizes, SKUs, discontinued items). When unsure, say it is in scope."""


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchDocuments(ToolInput):
    query: str = Field(description="What to look for, as a standalone question or statement")
    top_k: int = Field(default=5, description=f"Number of chunks, at most {MAX_TOP_K}")


class FilterAndSearch(ToolInput):
    query: str = Field(description="What to look for, as a standalone question or statement")
    doc_type: Literal["policy", "product"] | None = None
    updated_after: date | None = Field(default=None, description="Inclusive")
    updated_before: date | None = Field(default=None, description="Inclusive")


class GetDocumentById(ToolInput):
    doc_id: str = Field(description="`doc_id` from an earlier search result")
    section: str | None = Field(
        default=None, description="A chunk_index, or text such as a heading that the chunk holds"
    )


class CheckQueryScope(ToolInput):
    question: str


class CitationInput(ToolInput):
    chunk_id: int
    quote: str = Field(description="Short text copied word for word from that chunk")


class GenerateFinalAnswer(ToolInput):
    answer: str
    citations: list[CitationInput]
    confidence: Literal["high", "medium", "low"]


class Scope(BaseModel):
    in_scope: bool
    reason: str


FINAL_TOOL = "generate_final_answer"

TOOLS: dict[str, tuple[type[ToolInput], str]] = {
    "search_documents": (
        SearchDocuments,
        "Search the knowledge base. Returns the most relevant chunks with their sources. Use it "
        "for any question that needs information. Search once per separate fact.",
    ),
    "filter_and_search": (
        FilterAndSearch,
        "Search only one document type or date range. Use it when the question says which.",
    ),
    "get_document_by_id": (
        GetDocumentById,
        "Read a document, or one section of it, to see more around a search result. Not for "
        "first discovery.",
    ),
    "check_query_scope": (
        CheckQueryScope,
        "Check whether the knowledge base covers a question. Call it first only when the "
        "question seems unrelated to the store or its products.",
    ),
    FINAL_TOOL: (
        GenerateFinalAnswer,
        "Give the answer to the customer. Call it once, when you have enough information or "
        "know that the knowledge base lacks it.",
    ),
}


def tool_params() -> list[BetaToolParam]:
    # transform_schema drops JSON Schema keywords that strict tools reject.
    return [
        {
            "name": name,
            "description": description,
            "input_schema": transform_schema(model),
            "strict": True,
        }
        for name, (model, description) in TOOLS.items()
    ]


class ToolError(Exception):
    """Reported to the model, which can correct itself."""


@dataclass
class Toolbox:
    conn: psycopg.Connection
    retriever: Retriever
    client: anthropic.Anthropic
    small_model: str
    visibility: list[str]
    usage: Usage
    filters: Filters = NO_FILTERS  # set by the caller; the model can only narrow further
    seen: dict[int, SearchHit] = field(default_factory=dict)  # every chunk shown to the model
    degraded: list[str] = field(default_factory=list)  # what retrieval had to do without

    def run(self, name: str, arguments: object) -> dict[str, object]:
        if name not in TOOLS or name == FINAL_TOOL:
            raise ToolError(f"unknown tool {name}")
        try:
            request = TOOLS[name][0].model_validate(arguments)
        except ValidationError as error:
            raise ToolError(f"invalid input: {error}") from error
        try:
            match request:
                case SearchDocuments():
                    return self._search(request.query, request.top_k, self.filters)
                case FilterAndSearch():
                    return self._search(request.query, 5, self._narrow(request))
                case GetDocumentById():
                    return self._document(request)
                case CheckQueryScope():
                    return self._scope(request.question)
                case _:
                    raise ToolError(f"unknown tool {name}")
        except psycopg.OperationalError:
            raise  # an outage: the model would report it as a fact that is missing
        except (psycopg.Error, anthropic.APIError) as error:
            raise ToolError(f"{name} failed: {type(error).__name__}") from error

    def _narrow(self, request: FilterAndSearch) -> Filters:
        base = self.filters
        if base.doc_type and request.doc_type and base.doc_type != request.doc_type:
            raise ToolError(f"this request is limited to doc_type={base.doc_type}")
        afters = [d for d in (base.updated_after, request.updated_after) if d]
        befores = [d for d in (base.updated_before, request.updated_before) if d]
        return Filters(
            base.doc_type or request.doc_type,
            max(afters, default=None),
            min(befores, default=None),
        )

    def _search(self, query: str, top_k: int, filters: Filters) -> dict[str, object]:
        top_k = min(max(top_k, 1), MAX_TOP_K)
        hits = self.retriever.retrieve(
            self.conn, query, self.visibility, top_k, filters, self.degraded
        )
        return {"chunks": self._show(hits)}

    def _document(self, request: GetDocumentById) -> dict[str, object]:
        hits = document_chunks(self.conn, request.doc_id, self.visibility, self.filters)
        section = (request.section or "").strip().lower()
        if section.isdigit():
            hits = [h for h in hits if h.chunk_index == int(section)]
        elif section:
            hits = [h for h in hits if section in h.content.lower()]
        if not hits:
            # The same message for a hidden document and a missing one.
            raise ToolError("no such document or section")
        result: dict[str, object] = {"chunks": self._show(hits[:MAX_DOCUMENT_CHUNKS])}
        if len(hits) > MAX_DOCUMENT_CHUNKS:
            result["truncated"] = True
        return result

    def _show(self, hits: list[SearchHit]) -> list[dict[str, object]]:
        for hit in hits:
            self.seen.setdefault(hit.chunk_id, hit)
        return [
            {
                "chunk_id": hit.chunk_id,
                "doc_id": hit.source_path,
                "chunk_index": hit.chunk_index,
                "title": hit.title,
                "last_updated": hit.last_updated.isoformat() if hit.last_updated else None,
                "content": hit.content,
            }
            for hit in hits
        ]

    def _scope(self, question: str) -> dict[str, object]:
        with span("model_call", purpose="scope_tool", model=self.small_model):
            response = self.client.messages.parse(
                model=self.small_model,
                max_tokens=1000,
                system=SCOPE_SYSTEM,
                thinking={"type": "disabled"},
                output_config={"effort": "low"},
                output_format=Scope,
                messages=[{"role": "user", "content": question}],
                timeout=SMALL_MODEL_TIMEOUT_SECONDS,
            )
        self.usage.add_response(response.model, response.usage)
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise ToolError("the scope check did not finish")
        return response.parsed_output.model_dump()
