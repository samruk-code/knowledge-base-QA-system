"""Ask a running service a few golden questions: is it up, citing, and refusing?

It checks behaviour, not quality, which `run` measures. Follow-ups are left out, because the
service owns the history.
"""

from collections.abc import Callable
from typing import Any

import httpx

from kbqa.evals.dataset import Case

TIMEOUT = 120.0


def check(case: Case, response: dict[str, Any]) -> str | None:
    """What is wrong with the response, if anything."""
    if response["degraded"]:
        return f"degraded: {', '.join(response['degraded'])}"
    if not case.answerable:
        return None if response["abstained"] else "answered a question it should refuse"
    if response["abstained"]:
        return "refused a question it should answer"
    return None if response["citations"] else "no citations"


def smoke(url: str, cases: list[Case], progress: Callable[[str], None]) -> list[str]:
    problems = []
    with httpx.Client(base_url=url, timeout=TIMEOUT) as client:
        client.get("/health").raise_for_status()
        for case in cases:
            progress(case.id)
            response = client.post("/query", json={"question": case.question})
            if response.status_code != 200:
                problems.append(f"{case.id}: HTTP {response.status_code}")
            elif problem := check(case, response.json()):
                problems.append(f"{case.id}: {problem}")
    return problems
