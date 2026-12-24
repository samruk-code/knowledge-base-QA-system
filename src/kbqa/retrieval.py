"""The retrieval pipeline: candidates (dense, BM25 or both), then optional reranking."""

import logging
from dataclasses import dataclass, replace
from typing import Literal

import psycopg

from kbqa.config import Settings
from kbqa.embeddings import Embedder
from kbqa.models import SearchHit, indexed_text
from kbqa.observability import span
from kbqa.rerank import LazyReranker, LocalReranker, Reranker
from kbqa.search import NO_FILTERS, Filters, bm25_search, dense_search, reciprocal_rank_fusion

Mode = Literal["dense", "bm25", "hybrid"]

# Added to `degraded` when a model fails.
KEYWORD_ONLY = "keyword_search_only"
UNRANKED = "unranked_results"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Retriever:
    embedder: Embedder
    mode: Mode = "hybrid"
    reranker: Reranker | None = None
    candidates: int = 20  # taken from each search before fusing and reranking

    def retrieve(
        self,
        conn: psycopg.Connection,
        question: str,
        visibility: list[str],
        top_k: int = 5,
        filters: Filters = NO_FILTERS,
        degraded: list[str] | None = None,
    ) -> list[SearchHit]:
        """Falls back if a model fails, and says so in `degraded`. Database errors are raised."""
        degraded = [] if degraded is None else degraded
        with span("retrieval", query=question, mode=self.mode) as data:
            hits = self._retrieve(conn, question, visibility, top_k, filters, degraded)
            data["chunks"] = [
                {
                    "chunk_id": h.chunk_id,
                    "source": f"{h.source_path}#{h.chunk_index}",
                    "score": round(h.score, 4),
                }
                for h in hits
            ]
        return hits

    def _retrieve(
        self,
        conn: psycopg.Connection,
        question: str,
        visibility: list[str],
        top_k: int,
        filters: Filters,
        degraded: list[str],
    ) -> list[SearchHit]:
        depth = max(self.candidates, top_k)
        rankings = []
        vector = None
        if self.mode != "bm25":
            try:
                vector = self.embedder.embed([question], "query")[0]
            except Exception:  # model runtimes raise many types
                logger.warning("embedding failed, searching by keywords", exc_info=True)
                degraded.append(KEYWORD_ONLY)
        if vector is not None:
            rankings.append(dense_search(conn, vector, visibility, depth, filters))
        if self.mode != "dense" or vector is None:
            rankings.append(bm25_search(conn, question, visibility, depth, filters))
        hits = reciprocal_rank_fusion(rankings) if len(rankings) > 1 else rankings[0]

        if self.reranker is None or not hits:
            return hits[:top_k]
        hits = hits[:depth]
        texts = [indexed_text(h.context, h.content) for h in hits]
        try:
            scores = self.reranker.score(question, texts)
        except Exception:
            logger.warning("reranking failed", exc_info=True)
            degraded.append(UNRANKED)
            return hits[:top_k]
        ranked = sorted(zip(scores, hits, strict=True), key=lambda pair: -pair[0])
        return [replace(hit, score=score) for score, hit in ranked[:top_k]]


def make_retriever(settings: Settings, embedder: Embedder) -> Retriever:
    model = settings.rerank_model
    reranker = LazyReranker(lambda: LocalReranker(model)) if model else None
    return Retriever(embedder, settings.retrieval_mode, reranker, settings.rerank_candidates)
