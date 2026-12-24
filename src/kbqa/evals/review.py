"""Hand-check a sample of the judge's verdicts and measure how often a person agrees."""

import random
from typing import Any

CRITERIA = ("faithful", "relevant", "correct")


def make_sheet(run: dict[str, Any], size: int, seed: int = 0) -> list[dict[str, Any]]:
    """Sample judged answers, taking the failed verdicts first: they are rare and costly.

    The judge's verdicts are left out so that they cannot sway the reviewer.
    """
    judged = [r for r in run["results"] if "judge_reasoning" in r]
    random.Random(seed).shuffle(judged)
    judged.sort(key=lambda r: all(r[c] for c in CRITERIA))  # stable: failures first
    failed = [r for r in judged if not all(r[c] for c in CRITERIA)][: size // 2]
    passed = [r for r in judged if all(r[c] for c in CRITERIA)][: size - len(failed)]
    return [
        {
            "id": r["id"],
            "question": r["question"],
            "answer": r["answer"],
            "passages": r["judge_input"],
            **{f"human_{c}": None for c in CRITERIA},
        }
        for r in failed + passed
    ]


def agreement(run: dict[str, Any], sheet: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    """(agreements, labels) per criterion, ignoring labels left as null."""
    verdicts = {r["id"]: r for r in run["results"]}
    scores = {}
    for criterion in CRITERIA:
        labelled = [row for row in sheet if row[f"human_{criterion}"] is not None]
        agreed = sum(
            row[f"human_{criterion}"] == verdicts[row["id"]][criterion] for row in labelled
        )
        scores[criterion] = (agreed, len(labelled))
    return scores
