from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import anthropic
import pytest

from kbqa.evals.dataset import Case, Evidence, load_cases
from kbqa.evals.gate import make_baseline, regressions
from kbqa.evals.judge import JudgeError, judge
from kbqa.evals.metrics import percentile, recall_at_k, reciprocal_rank
from kbqa.evals.review import agreement, make_sheet
from kbqa.evals.runner import summarize
from kbqa.models import SearchHit
from kbqa.pricing import cost_usd

ROOT = Path(__file__).parents[2]
CASES = load_cases(ROOT / "data" / "eval" / "golden.jsonl")


def hit(doc: str, content: str) -> SearchHit:
    return SearchHit(1, 0, content, 0.5, doc, "Title", f"kb://{doc}")


def test_golden_set_matches_the_corpus() -> None:
    assert 30 <= len(CASES) <= 80
    assert {c.category for c in CASES} == {
        "single_doc",
        "multi_doc",
        "follow_up",
        "out_of_scope",
        "exact_term",
        "conflict",
    }
    for case in CASES:
        assert case.evidence or not case.answerable, case.id
        assert bool(case.history) == (case.category == "follow_up"), case.id
        for item in case.evidence:
            text = (ROOT / "docs" / "corpus" / item.doc).read_text(encoding="utf-8")
            assert item.quote in text, case.id


def test_recall_and_reciprocal_rank() -> None:
    evidence = [Evidence(doc="a.md", quote="x"), Evidence(doc="b.md", quote="y")]
    hits = [hit("b.md", "x"), hit("a.md", "has x"), hit("b.md", "has y")]

    assert recall_at_k(hits, evidence, 1) == 0  # right text, wrong document
    assert recall_at_k(hits, evidence, 2) == 0.5
    assert recall_at_k(hits, evidence, 3) == 1
    assert reciprocal_rank(hits, evidence) == 0.5
    assert reciprocal_rank([], evidence) == 0


def test_percentile_and_cost() -> None:
    assert percentile([4, 1, 3, 2], 50) == 2
    assert percentile([4, 1, 3, 2], 95) == 4
    assert cost_usd("claude-opus-5-6", 1_000_000, 100_000) == 6.0
    assert cost_usd("unknown", 1, 1) is None


def test_summary_separates_abstentions_and_errors() -> None:
    results = [
        {"category": "single_doc", "abstained": False, "correct": True, "faithful": True},
        {"category": "single_doc", "abstained": True, "correct": False},
        {"category": "single_doc", "error": "generation: overloaded"},
        {"category": "out_of_scope", "abstained": True},
    ]

    summary = summarize(results)

    assert summary["answer_rate"] == 0.5
    assert summary["correctness"] == 0.5
    assert summary["faithfulness"] == 1
    assert summary["abstention_accuracy"] == 1
    assert summary["false_answer_rate"] == 0
    assert summary["false_abstention_rate"] == 0.5
    assert summary["errors"] == 1
    assert "mrr" not in summary


def test_gate() -> None:
    run = {"results": [{"id": "a"}], "summary": {"mrr": 0.9, "latency_p50_s": 1.0}}
    baseline = make_baseline(run)

    assert baseline["metrics"] == {"mrr": 0.9}
    assert regressions(run, baseline, 0.05) == []
    assert regressions(run | {"summary": {"mrr": 0.86}}, baseline, 0.05) == []
    assert "fell" in regressions(run | {"summary": {"mrr": 0.8}}, baseline, 0.05)[0]
    assert "not measured" in regressions(run | {"summary": {}}, baseline, 0.05)[0]
    assert "differ" in regressions(run | {"results": []}, baseline, 0.05)[0]


def test_review_hides_verdicts_and_measures_agreement() -> None:
    row: dict[str, Any] = {
        "question": "q",
        "answer": "a",
        "judge_input": [],
        "judge_reasoning": "r",
        "faithful": True,
        "relevant": True,
        "correct": True,
    }
    run = {"results": [row | {"id": "good"}, row | {"id": "bad", "correct": False}]}

    sheet = make_sheet(run, 2)

    assert [r["id"] for r in sheet] == ["bad", "good"]
    assert "correct" not in sheet[0]
    for labelled in sheet:
        labelled["human_correct"] = True
    assert agreement(run, sheet) == {"faithful": (0, 0), "relevant": (0, 0), "correct": (1, 2)}


def test_unfinished_judge_raises() -> None:
    response = SimpleNamespace(stop_reason="refusal", parsed_output=None)
    messages = SimpleNamespace(parse=lambda **_: response)
    client = cast(anthropic.Anthropic, SimpleNamespace(beta=SimpleNamespace(messages=messages)))
    case: Case = CASES[0]

    with pytest.raises(JudgeError, match="refusal"):
        judge(client, "model", case, "answer", [])
