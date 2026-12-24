"""Compare retrieval configurations on the golden set.

uv run python scripts/experiments.py               # local models only, free
uv run python scripts/experiments.py --contextual  # also calls the Claude API
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anthropic

from kbqa.chunking import Strategy, make_chunker
from kbqa.config import get_settings
from kbqa.contextualize import Contextualizer
from kbqa.db import apply_schema, connect
from kbqa.embeddings import LocalEmbedder
from kbqa.evals.dataset import load_cases
from kbqa.evals.metrics import cost_usd
from kbqa.evals.runner import run, summarize
from kbqa.ingest import ingest_directory
from kbqa.rerank import LocalReranker
from kbqa.retrieval import Mode, Retriever

ROOT = Path(__file__).parents[1]
SCHEMA = "kbqa_experiments"

RERANKERS = {
    "minilm": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "bge": "BAAI/bge-reranker-base",
}
CHUNKINGS: list[tuple[Strategy, int, int]] = [
    ("fixed", 1200, 200),  # the Phase 1 baseline
    ("fixed", 600, 200),
    ("fixed", 800, 200),
    ("fixed", 1200, 0),
    ("fixed", 1800, 300),
    ("headings", 600, 200),
    ("headings", 1200, 200),
]
RETRIEVALS: list[tuple[Mode, str]] = [
    ("dense", ""),
    ("bm25", ""),
    ("hybrid", ""),
    ("dense", "minilm"),
    ("hybrid", "minilm"),
    ("dense", "bge"),
    ("hybrid", "bge"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contextual", action="store_true", help="add contextual retrieval")
    parser.add_argument("--rerankers", nargs="*", choices=list(RERANKERS), default=list(RERANKERS))
    args = parser.parse_args()
    retrievals = [(mode, r) for mode, r in RETRIEVALS if not r or r in args.rerankers]

    settings = get_settings()
    cases = load_cases(ROOT / "data" / "eval" / "golden.jsonl")
    embedder = LocalEmbedder(settings.embedding_model)
    rerankers = {name: LocalReranker(RERANKERS[name]) for name in args.rerankers}
    client = None
    if args.contextual:
        api_key = settings.anthropic_api_key.get_secret_value() or None
        client = anthropic.Anthropic(api_key=api_key)

    rows: list[dict[str, Any]] = []
    with connect(settings.database_url) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {SCHEMA}")
        conn.execute(f"SET search_path TO {SCHEMA}, public")
        apply_schema(conn)
        for contextual in [False, True] if client else [False]:
            for strategy, size, overlap in CHUNKINGS:
                contextualizer = None
                if contextual:
                    assert client is not None
                    contextualizer = Contextualizer(client, settings.llm_model)
                chunker = make_chunker(strategy, size, overlap)
                ingest_directory(conn, ROOT / "docs" / "corpus", chunker, embedder, contextualizer)
                count = conn.execute("SELECT count(*) FROM chunks").fetchone()
                assert count is not None
                chunking = f"{strategy} {size}/{overlap}" + (" +context" if contextual else "")
                if contextualizer:
                    usage = contextualizer.usage
                    billed = (  # cache writes cost 1.25x and cache reads 0.1x of input
                        usage["input"] + 1.25 * usage["cache_write"] + 0.1 * usage["cache_read"]
                    )
                    cost = cost_usd(settings.llm_model, int(billed), usage["output"])
                    print(f"{chunking}: {usage}, about ${cost or 0:.4f}")
                for mode, rerank in retrievals:
                    retriever = Retriever(embedder, mode, rerankers.get(rerank))
                    results = run(conn, retriever, cases, None)
                    row = {"chunking": chunking, "chunks": count[0], "mode": mode}
                    row |= {"rerank": rerank or "-", **summarize(results)}
                    row["misses"] = [r["id"] for r in results if r.get("recall@5", 1) < 1]
                    rows.append(row)
                    print(f"done: {chunking} {mode} {row['rerank']}", flush=True)

    columns = ["recall@1", "recall@3", "recall@5", "mrr"]
    print("| Chunking | Chunks | Search | Rerank | " + " | ".join(columns), end="")
    print(" | chars in top 5 | p50 ms | p95 ms | incomplete at 5 |")
    print("|---" * 12 + "|")
    for row in rows:
        values = [row["chunking"], str(row["chunks"]), row["mode"], row["rerank"]]
        values += [f"{row[c]:.3f}" for c in columns]
        values += [f"{row['mean_context_chars']:.0f}"]
        values += [f"{row[f'retrieval_p{p}_s'] * 1000:.0f}" for p in (50, 95)]
        values += [" ".join(row["misses"]) or "none"]
        print("| " + " | ".join(values) + " |")

    path = ROOT / "data" / "eval" / "runs" / f"experiments-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
