"""The retrieval pipeline: candidates (dense, BM25 or both), then optional reranking."""

from dataclasses import dataclass, replace
from typing import Literal

import psycopg

from kbqa.config import Settings
from kbqa.embeddings import Embedder
from kbqa.models import SearchHit, indexed_text
from kbqa.rerank import LocalReranker, Reranker
from kbqa.search import NO_FILTERS, Filters, bm25_search, dense_search, reciprocal_rank_fusion

Mode = Literal["dense", "bm25", "hybrid"]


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
    ) -> list[SearchHit]:
        depth = max(self.candidates, top_k)
        rankings = []
        if self.mode != "bm25":
            vector = self.embedder.embed([question], "query")[0]
            rankings.append(dense_search(conn, vector, visibility, depth, filters))
        if self.mode != "dense":
            rankings.append(bm25_search(conn, question, visibility, depth, filters))
        hits = reciprocal_rank_fusion(rankings) if len(rankings) > 1 else rankings[0]

        if self.reranker is None or not hits:
            return hits[:top_k]
        hits = hits[:depth]
        scores = self.reranker.score(question, [indexed_text(h.context, h.content) for h in hits])
        ranked = sorted(zip(scores, hits, strict=True), key=lambda pair: -pair[0])
        return [replace(hit, score=score) for score, hit in ranked[:top_k]]


def make_retriever(settings: Settings, embedder: Embedder) -> Retriever:
    reranker = LocalReranker(settings.rerank_model) if settings.rerank_model else None
    return Retriever(embedder, settings.retrieval_mode, reranker, settings.rerank_candidates)
