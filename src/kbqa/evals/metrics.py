"""Retrieval metrics, percentiles and cost."""

import math

from kbqa.evals.dataset import Evidence
from kbqa.models import SearchHit


def _contains(hit: SearchHit, evidence: Evidence) -> bool:
    return hit.source_path == evidence.doc and evidence.quote in hit.content


def recall_at_k(hits: list[SearchHit], evidence: list[Evidence], k: int) -> float:
    """Share of the evidence quotes found in the first k chunks."""
    if not evidence:
        raise ValueError("recall is undefined without evidence")
    found = sum(any(_contains(hit, item) for hit in hits[:k]) for item in evidence)
    return found / len(evidence)


def reciprocal_rank(hits: list[SearchHit], evidence: list[Evidence]) -> float:
    """1 / rank of the first chunk holding any evidence, or 0 if none does."""
    for rank, hit in enumerate(hits, start=1):
        if any(_contains(hit, item) for item in evidence):
            return 1 / rank
    return 0.0


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(math.ceil(p / 100 * len(ordered)) - 1, 0)]
