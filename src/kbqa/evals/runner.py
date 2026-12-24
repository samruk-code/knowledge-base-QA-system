"""Run the golden set through the pipeline and summarize the results."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import anthropic
import psycopg

from kbqa.agent.loop import Agent, run_agent
from kbqa.agent.usage import Tokens, Usage
from kbqa.condense import condense
from kbqa.evals.dataset import Case
from kbqa.evals.judge import JudgeError, judge
from kbqa.evals.metrics import percentile, recall_at_k, reciprocal_rank
from kbqa.generate import GenerationError, generate
from kbqa.guardrails import BLOCKED, in_scope
from kbqa.models import SearchHit
from kbqa.pricing import cost_usd
from kbqa.retrieval import Retriever

RECALL_AT = (1, 3, 5, 10)
TOP_K = 5  # chunks sent to the model, the same as the API's default


@dataclass(frozen=True)
class Models:
    client: anthropic.Anthropic
    answer: str
    judge: str
    agent: Agent | None = None  # set to evaluate the agent in place of the pipeline
    small: str = ""  # rewrites follow-ups and checks scope
    scope_check: bool = False


def run_case(
    conn: psycopg.Connection, retriever: Retriever, case: Case, models: Models | None
) -> dict[str, Any]:
    """Evaluate one case. Without `models`, only retrieval is measured."""
    if models and models.agent:
        return _agent_case(conn, case, models, models.agent)
    usage = Usage()
    question, condense_seconds = case.question, 0.0
    if models and case.history:  # retrieval-only runs search the follow-up as written
        started = time.perf_counter()
        question = condense(models.client, models.small, case.history, case.question, usage)
        condense_seconds = time.perf_counter() - started
    started = time.perf_counter()
    hits = retriever.retrieve(conn, question, visibility=["public"], top_k=max(RECALL_AT))
    retrieval_seconds = time.perf_counter() - started

    result: dict[str, Any] = {
        "id": case.id,
        "category": case.category,
        "question": case.question,
        "retrieved": [
            {"doc": h.source_path, "chunk_index": h.chunk_index, "score": round(h.score, 4)}
            for h in hits
        ],
        "retrieval_seconds": retrieval_seconds,
        # Text the model would read. Bigger chunks raise recall@k by sending more of it.
        "context_chars": sum(len(h.content) for h in hits[:TOP_K]),
    }
    if question != case.question:
        result["standalone_question"] = question
    if case.evidence and case.answerable:
        for k in RECALL_AT:
            result[f"recall@{k}"] = recall_at_k(hits, case.evidence, k)
        result["reciprocal_rank"] = reciprocal_rank(hits, case.evidence)
        # Share of the evidence that reached the model, comparable with the agent's.
        result["evidence_recall"] = recall_at_k(hits, case.evidence, TOP_K)
    if models:
        _answer(case, question, hits[:TOP_K], models, usage, condense_seconds, result)
    return result


def _cost(usage: Usage) -> float | None:
    """None if any model has no known price."""
    costs = [
        cost_usd(model, t.input, t.output, t.cache_read, t.cache_write)
        for model, t in usage.by_model.items()
    ]
    known = [cost for cost in costs if cost is not None]
    return sum(known) if len(known) == len(costs) else None


def _blocked(question: str, models: Models, usage: Usage) -> bool:
    return models.scope_check and not in_scope(models.client, models.small, question, usage)


def _block(case: Case, models: Models, usage: Usage, result: dict[str, Any]) -> None:
    result.update(
        answer=BLOCKED,
        abstained=True,
        blocked=True,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cost_usd=_cost(usage),
    )
    _grade(case, BLOCKED, [], models, result)


def _answer(
    case: Case,
    question: str,
    hits: list[SearchHit],
    models: Models,
    usage: Usage,
    condense_seconds: float,
    result: dict[str, Any],
) -> None:
    # API failures land in `error`, so they are never counted as wrong answers.
    started = time.perf_counter()
    if _blocked(question, models, usage):
        _block(case, models, usage, result)
        return
    try:
        answer = generate(models.client, models.answer, question, hits)
    except (anthropic.APIError, GenerationError) as error:
        result["error"] = f"generation: {error}"
        return
    result["latency_seconds"] = (
        condense_seconds + result["retrieval_seconds"] + time.perf_counter() - started
    )
    if answer.model:  # empty when there were no hits and so no call
        usage.add(answer.model, Tokens(answer.input_tokens, answer.output_tokens))
    result.update(
        answer=answer.text,
        model=answer.model,
        abstained=answer.abstained,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cost_usd=_cost(usage),
    )
    _grade(case, answer.text, hits, models, result)


def _agent_case(
    conn: psycopg.Connection, case: Case, models: Models, agent: Agent
) -> dict[str, Any]:
    result: dict[str, Any] = {"id": case.id, "category": case.category, "question": case.question}
    started = time.perf_counter()
    usage = Usage()
    question = case.question
    if case.history:
        question = condense(models.client, models.small, case.history, question, usage)
        if question != case.question:
            result["standalone_question"] = question
    if _blocked(question, models, usage):
        _block(case, models, usage, result)
        return result
    try:
        run = run_agent(agent, conn, question, visibility=["public"])
    except (anthropic.APIError, GenerationError) as error:
        result["error"] = f"generation: {error}"
        return result
    run.usage.merge(usage)
    result.update(
        latency_seconds=time.perf_counter() - started,
        answer=run.text,
        model=agent.model,
        abstained=run.abstained,
        confidence=run.confidence,
        stop=run.stop,
        iterations=run.iterations,
        steps=run.steps,
        input_tokens=run.usage.input_tokens,
        output_tokens=run.usage.output_tokens,
        cache_read_tokens=run.usage.cache_read_tokens,
        cost_usd=_cost(run.usage),
        context_chars=sum(len(h.content) for h in run.hits),
    )
    if case.evidence and case.answerable:
        result["evidence_recall"] = (
            recall_at_k(run.hits, case.evidence, len(run.hits)) if run.hits else 0.0
        )
    _grade(case, run.text, run.hits, models, result)
    return result


def _grade(
    case: Case, text: str, hits: list[SearchHit], models: Models, result: dict[str, Any]
) -> None:
    abstained = result["abstained"]
    if abstained:  # nothing to judge: right for out-of-scope questions, wrong otherwise
        if case.answerable:
            result.update(relevant=False, correct=False)
        return
    try:
        judgement = judge(models.client, models.judge, case, text, hits)
    except (anthropic.APIError, JudgeError) as error:
        result["error"] = f"judge: {error}"
        return
    result.update(
        faithful=judgement.verdict.faithful,
        relevant=judgement.verdict.relevant,
        correct=judgement.verdict.correct,
        judge_reasoning=judgement.verdict.reasoning,
        judge_input=[h.content for h in hits],
        judge_cost_usd=cost_usd(models.judge, judgement.input_tokens, judgement.output_tokens),
    )


def run(
    conn: psycopg.Connection,
    retriever: Retriever,
    cases: list[Case],
    models: Models | None,
    progress: Callable[[str], None] = lambda _: None,
) -> list[dict[str, Any]]:
    retriever.retrieve(conn, "warm up", ["public"])  # keep one-off model setup out of latency
    results = []
    for number, case in enumerate(cases, start=1):
        progress(f"[{number}/{len(cases)}] {case.id}")
        results.append(run_case(conn, retriever, case, models))
    return results


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return sum(values) / len(values) if values else None


def summarize(results: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate per-case results. Metrics with no data are left out."""
    answerable = [r for r in results if r["category"] != "out_of_scope"]
    out_of_scope = [r for r in results if r["category"] == "out_of_scope"]
    summary = {f"recall@{k}": _mean(results, f"recall@{k}") for k in RECALL_AT}
    summary["mrr"] = _mean(results, "reciprocal_rank")
    summary["evidence_recall"] = _mean(results, "evidence_recall")
    summary["mean_iterations"] = _mean(results, "iterations")

    answered = [r for r in answerable if "abstained" in r]
    if answered:
        summary["answer_rate"] = 1 - sum(r["abstained"] for r in answered) / len(answered)
    summary["abstention_accuracy"] = _mean(out_of_scope, "abstained")
    # The two ways to get abstention wrong; lower is better.
    refused_out_of_scope = summary["abstention_accuracy"]
    if refused_out_of_scope is not None:
        summary["false_answer_rate"] = 1 - refused_out_of_scope
    summary["false_abstention_rate"] = _mean(answerable, "abstained")
    for key, name in (
        ("faithful", "faithfulness"),
        ("relevant", "relevance"),
        ("correct", "correctness"),
    ):
        summary[name] = _mean(results if key == "faithful" else answerable, key)

    summary["mean_context_chars"] = _mean(results, "context_chars")
    for field, name in (("retrieval_seconds", "retrieval"), ("latency_seconds", "latency")):
        seconds = [r[field] for r in results if field in r]
        if seconds:
            summary[f"{name}_p50_s"] = percentile(seconds, 50)
            summary[f"{name}_p95_s"] = percentile(seconds, 95)
    keys = ("input_tokens", "output_tokens", "cache_read_tokens", "cost_usd", "judge_cost_usd")
    for key in keys:
        summary[f"mean_{key}"] = _mean(results, key)
    if any("error" in r for r in results):
        summary["errors"] = sum("error" in r for r in results)
    return {name: value for name, value in summary.items() if value is not None}
