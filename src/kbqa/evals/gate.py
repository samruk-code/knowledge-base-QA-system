"""Fail a run whose quality dropped below a committed baseline."""

from typing import Any

# Higher is better for each of these. Latency and cost vary by machine, so they do not gate.
GATED = (
    "recall@1",
    "recall@3",
    "recall@5",
    "recall@10",
    "mrr",
    "answer_rate",
    "abstention_accuracy",
    "faithfulness",
    "relevance",
    "correctness",
)


def make_baseline(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_ids": sorted(r["id"] for r in run["results"]),
        "metrics": {k: v for k, v in run["summary"].items() if k in GATED},
    }


def regressions(run: dict[str, Any], baseline: dict[str, Any], threshold: float) -> list[str]:
    """Reasons to fail the run. An empty list means it passes."""
    if sorted(r["id"] for r in run["results"]) != baseline["case_ids"]:
        return ["the cases differ from the baseline's: review, then use --update-baseline"]
    problems = []
    if run["summary"].get("errors"):
        problems.append(f"{run['summary']['errors']:.0f} cases failed with errors")
    for name, expected in baseline["metrics"].items():
        actual = run["summary"].get(name)
        if actual is None:
            problems.append(f"{name} was not measured")
        elif actual < expected - threshold:
            problems.append(f"{name} fell from {expected:.3f} to {actual:.3f}")
    return problems
