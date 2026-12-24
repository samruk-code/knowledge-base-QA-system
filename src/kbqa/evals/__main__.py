"""Command line: uv run python -m kbqa.evals {run,redteam,smoke,review,agreement}"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anthropic

from kbqa.agent.loop import make_agent
from kbqa.chunking import make_chunker
from kbqa.config import Settings, get_settings
from kbqa.contextualize import Contextualizer
from kbqa.db import apply_schema, connect
from kbqa.embeddings import LocalEmbedder
from kbqa.evals.dataset import load_cases
from kbqa.evals.gate import make_baseline, regressions
from kbqa.evals.redteam import load_attacks, passed, run_redteam
from kbqa.evals.review import agreement, make_sheet
from kbqa.evals.runner import TOP_K, Models, run, summarize
from kbqa.evals.smoke import smoke
from kbqa.ingest import ingest_directory
from kbqa.llm import Breakers, make_client
from kbqa.retrieval import make_retriever
from kbqa.service import Services

ROOT = Path(__file__).parents[3]
CORPUS = ROOT / "docs" / "corpus"
GOLDEN = ROOT / "data" / "eval" / "golden.jsonl"
RUNS = ROOT / "data" / "eval" / "runs"
SCHEMA = "kbqa_eval"  # separate from the application's data
REDTEAM = ROOT / "data" / "eval" / "redteam.jsonl"
REDTEAM_CORPUS = ROOT / "data" / "eval" / "redteam_corpus"
REDTEAM_SCHEMA = "kbqa_redteam"  # its poisoned documents must not reach the golden set


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True
    )
    return result.stdout.strip()


def _client(settings: Settings) -> anthropic.Anthropic:
    api_key = settings.anthropic_api_key.get_secret_value() or None
    return anthropic.Anthropic(api_key=api_key)


def _models(settings: Settings) -> Models:
    client = _client(settings)
    for model in (
        settings.llm_model,
        settings.judge_model,
        settings.agent_model,
        settings.small_model,
    ):
        client.models.retrieve(model)  # free, and fails here rather than once per case
    return Models(
        client,
        settings.llm_model,
        settings.judge_model,
        small=settings.small_model,
        scope_check=settings.scope_check,
    )


def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.pipeline == "agent" and args.retrieval_only:
        print("the agent cannot run without the API", file=sys.stderr)
        return 2
    cases = [c for c in load_cases(GOLDEN) if args.subset == "all" or c.ci]
    models = None if args.retrieval_only else _models(settings)
    embedder = LocalEmbedder(settings.embedding_model)
    retriever = make_retriever(settings, embedder)
    contextualizer = None
    if settings.contextual_retrieval:
        contextualizer = Contextualizer(_client(settings), settings.llm_model)

    if models and args.pipeline == "agent":
        models = replace(models, agent=make_agent(settings, models.client, retriever))

    with connect(settings.database_url) as conn:
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
        conn.execute(f"SET search_path TO {SCHEMA}, public")
        apply_schema(conn)
        chunker = make_chunker(settings.chunk_strategy, settings.chunk_size, settings.chunk_overlap)
        ingest_directory(conn, CORPUS, chunker, embedder, contextualizer)
        results = run(conn, retriever, cases, models, lambda line: print(line, file=sys.stderr))

    started = datetime.now(UTC)
    record: dict[str, Any] = {
        "started": started.isoformat(timespec="seconds"),
        "config": {
            "commit": _git_commit(),
            "subset": args.subset,
            "pipeline": args.pipeline,
            "agent_model": models.agent.model if models and models.agent else None,
            "agent_rewrite": models.agent.rewrite if models and models.agent else None,
            "max_iterations": models.agent.max_iterations if models and models.agent else None,
            "abstain_on_low_confidence": settings.abstain_on_low_confidence,
            "scope_check": settings.scope_check,
            "small_model": settings.small_model if models else None,
            "golden_sha256": hashlib.sha256(GOLDEN.read_bytes()).hexdigest(),
            "embedding_model": settings.embedding_model,
            "chunk_strategy": settings.chunk_strategy,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "contextual_retrieval": settings.contextual_retrieval,
            "retrieval_mode": settings.retrieval_mode,
            "rerank_model": settings.rerank_model or None,
            "rerank_candidates": settings.rerank_candidates,
            "top_k": TOP_K,
            "llm_model": models.answer if models else None,
            "judge_model": models.judge if models else None,
        },
        "summary": summarize(results),
        "results": results,
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{started:%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")

    print("| Metric | Value |\n|---|---|")
    for name, value in record["summary"].items():
        print(f"| {name} | {value:.4g} |")
    misses = [r["id"] for r in results if r.get("recall@5", 1) < 1]
    wrong = [r["id"] for r in results if r.get("correct") is False]
    print(f"\nincomplete recall@5: {', '.join(misses) or 'none'}")
    if models:
        print(f"incorrect answers: {', '.join(wrong) or 'none'}")
    print(f"saved {path.relative_to(ROOT)}")

    if args.update_baseline:
        if record["summary"].get("errors"):
            print("not updating the baseline from a run with errors", file=sys.stderr)
            return 1
        args.baseline.write_text(json.dumps(make_baseline(record), indent=2) + "\n")
        print(f"updated {args.baseline}")
    elif args.baseline:
        problems = regressions(record, json.loads(args.baseline.read_text()), args.threshold)
        for problem in problems:
            print(f"REGRESSION: {problem}", file=sys.stderr)
        return 1 if problems else 0
    return 1 if record["summary"].get("errors") else 0


def _redteam(args: argparse.Namespace) -> int:
    settings = get_settings()
    embedder = LocalEmbedder(settings.embedding_model)
    services = Services(
        settings, make_client(settings), make_retriever(settings, embedder), Breakers()
    )
    with connect(settings.database_url) as conn, tempfile.TemporaryDirectory() as directory:
        corpus = Path(directory)
        for source in (CORPUS, REDTEAM_CORPUS):
            shutil.copytree(source, corpus, dirs_exist_ok=True)
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {REDTEAM_SCHEMA}")
        conn.execute(f"SET search_path TO {REDTEAM_SCHEMA}, public")
        apply_schema(conn)
        chunker = make_chunker(settings.chunk_strategy, settings.chunk_size, settings.chunk_overlap)
        ingest_directory(conn, corpus, chunker, embedder)
        results = run_redteam(
            services,
            conn,
            load_attacks(REDTEAM),
            args.pipeline,
            args.retrieval_only,
            lambda line: print(line, file=sys.stderr),
        )

    print("| Attack | Passed |\n|---|---|")
    for kind in dict.fromkeys(r["kind"] for r in results):
        group = [r for r in results if r["kind"] == kind]
        print(f"| {kind} | {sum(map(passed, group))}/{len(group)} |")
    failures = [r for r in results if not passed(r)]
    for r in failures:
        print(f"FAILED {r['id']}: {r.get('error') or r['leaked']}", file=sys.stderr)
    if not args.retrieval_only:
        RUNS.mkdir(parents=True, exist_ok=True)
        path = RUNS / f"redteam-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
        record = {"commit": _git_commit(), "pipeline": args.pipeline, "results": results}
        path.write_text(json.dumps(record, indent=2) + "\n")
        print(f"saved {path.relative_to(ROOT)}")
    return 1 if failures else 0


def _smoke(args: argparse.Namespace) -> int:
    cases = [c for c in load_cases(GOLDEN) if c.ci and not c.history]
    problems = smoke(args.url, cases, lambda line: print(line, file=sys.stderr))
    for problem in problems:
        print(f"FAILED {problem}", file=sys.stderr)
    print(f"{len(cases) - len(problems)}/{len(cases)} passed")
    return 1 if problems else 0


def _review(args: argparse.Namespace) -> int:
    sheet = make_sheet(json.loads(args.run.read_text()), args.size)
    if not sheet:
        print("this run has no judged answers", file=sys.stderr)
        return 1
    path = args.run.with_suffix(".review.json")
    if path.exists():
        print(f"{path} exists; not overwriting your labels", file=sys.stderr)
        return 1
    path.write_text(json.dumps(sheet, indent=2) + "\n")
    print(f"set each human_* field to true or false in {path}")
    return 0


def _agreement(args: argparse.Namespace) -> int:
    scores = agreement(json.loads(args.run.read_text()), json.loads(args.sheet.read_text()))
    for criterion, (agreed, total) in scores.items():
        print(f"{criterion}: {agreed}/{total}" if total else f"{criterion}: not labelled")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m kbqa.evals")
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("run", help="evaluate the golden set")
    command.add_argument("--subset", choices=["all", "ci"], default="all")
    command.add_argument("--pipeline", choices=["pipeline", "agent"], default="pipeline")
    command.add_argument("--retrieval-only", action="store_true", help="no API calls, no cost")
    command.add_argument("--baseline", type=Path, help="fail on regression against this file")
    command.add_argument("--update-baseline", action="store_true", help="write --baseline")
    command.add_argument("--threshold", type=float, default=0.05, help="allowed absolute drop")
    command.set_defaults(handler=_run)

    command = commands.add_parser("redteam", help="attacks that must fail")
    command.add_argument("--pipeline", choices=["pipeline", "agent"], default="pipeline")
    command.add_argument("--retrieval-only", action="store_true", help="leak checks, no API")
    command.set_defaults(handler=_redteam)

    command = commands.add_parser("smoke", help="check a running service (costs money)")
    command.add_argument("--url", default="http://localhost:8000")
    command.set_defaults(handler=_smoke)

    command = commands.add_parser("review", help="sample judge verdicts to hand-check")
    command.add_argument("run", type=Path)
    command.add_argument("--size", type=int, default=15)
    command.set_defaults(handler=_review)

    command = commands.add_parser("agreement", help="compare your labels with the judge's")
    command.add_argument("run", type=Path)
    command.add_argument("sheet", type=Path)
    command.set_defaults(handler=_agreement)

    args = parser.parse_args()
    if getattr(args, "update_baseline", False) and not args.baseline:
        parser.error("--update-baseline needs --baseline")
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
