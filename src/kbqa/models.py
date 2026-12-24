"""Data passed between pipeline stages."""

from dataclasses import dataclass
from datetime import date
from typing import Literal


@dataclass(frozen=True)
class Document:
    source_path: str  # relative to the corpus root; the document's stable identity
    title: str
    url: str
    doc_type: str
    last_updated: date | None
    text: str
    visibility: str = "public"


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    chunk_index: int
    content: str
    score: float
    source_path: str
    title: str
    url: str
    context: str = ""  # generated description of the chunk, searched but never cited
    last_updated: date | None = None


@dataclass(frozen=True)
class Turn:
    """One earlier message of a conversation."""

    role: Literal["user", "assistant"]
    content: str


def indexed_text(context: str, content: str) -> str:
    """What the embedder, BM25 and the reranker read for a chunk."""
    return f"{context}\n\n{content}" if context else content
