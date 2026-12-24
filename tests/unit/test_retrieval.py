from typing import Any, cast

import psycopg
import pytest

from kbqa import retrieval
from kbqa.models import SearchHit
from kbqa.retrieval import Retriever
from kbqa.search import reciprocal_rank_fusion


def hit(chunk_id: int, content: str = "", context: str = "") -> SearchHit:
    return SearchHit(chunk_id, 0, content, 0.5, "a.md", "Title", "kb://a.md", context)


def test_fusion_prefers_chunks_both_rankings_agree_on() -> None:
    fused = reciprocal_rank_fusion([[hit(1), hit(2), hit(3)], [hit(3), hit(2), hit(4)]])

    assert [h.chunk_id for h in fused] == [3, 2, 1, 4]
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 61)


class LongestFirst:
    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(len(text)) for text in texts]


def test_reranker_sees_more_candidates_than_it_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    depths = []

    def fake_bm25(*args: Any) -> list[SearchHit]:
        depths.append(args[3])
        return [hit(1, "a"), hit(2, "b", context="longer"), hit(3, "ccc")]

    monkeypatch.setattr(retrieval, "bm25_search", fake_bm25)
    retriever = Retriever(cast(Any, None), "bm25", LongestFirst(), candidates=20)

    hits = retriever.retrieve(cast(psycopg.Connection, None), "q", ["public"], top_k=2)

    assert [h.chunk_id for h in hits] == [2, 3]
    assert depths == [20]
