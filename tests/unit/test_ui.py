from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from kbqa.evals.dataset import Case
from kbqa.evals.smoke import check
from kbqa.ui import client as api
from kbqa.ui.app import WITHDRAWN
from kbqa.ui.render import highlight, safe_markdown

APP = str(Path(__file__).parents[2] / "src" / "kbqa" / "ui" / "app.py")

RESPONSE = {
    "answer": "Standard shipping is $5.95.",
    "citations": [
        {
            "title": "Policies",
            "url": "kb://policy.md",
            "chunk_id": 7,
            "cited_text": "$5.95",
            "chunk_text": "Standard: $5.95",
            "last_updated": "2026-12-09",
        }
    ],
    "abstained": False,
    "confidence": None,
    "degraded": ["fallback_model"],
    "session_id": "s-1",
    "request_id": "r-1",
}


def run(monkeypatch: pytest.MonkeyPatch, *events: dict[str, Any]) -> tuple[AppTest, list[Any]]:
    bodies: list[Any] = []

    def stream(url: str, body: dict[str, Any], headers: dict[str, str]) -> Iterator[Any]:
        bodies.append(body)
        yield from events

    monkeypatch.setattr(api, "stream_query", stream)
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.chat_input[0].set_value("Shipping cost?").run()
    assert not app.exception
    return app, bodies


def test_shows_the_answer_sources_and_how_it_was_degraded(monkeypatch: pytest.MonkeyPatch) -> None:
    app, bodies = run(monkeypatch, {"type": "final", "response": RESPONSE})

    assert "Standard shipping is \\$5.95." in [m.value for m in app.markdown]
    assert app.expander[0].label == "1. Policies (updated 2026-12-09)"
    assert "backup model" in app.warning[0].value
    assert app.session_state.session_id == "s-1"
    assert bodies[0]["session_id"] is None


def test_an_unverified_draft_is_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    final = RESPONSE | {"answer": "I don't know.", "abstained": True, "citations": []}
    app, _ = run(
        monkeypatch,
        {"type": "token", "text": "Shipping is free"},
        {"type": "final", "response": final},
    )

    assert app.info[0].value == "I don't know."
    assert WITHDRAWN in [c.value for c in app.caption]
    assert not any("free" in m.value for m in app.markdown)


def test_an_error_removes_the_draft(monkeypatch: pytest.MonkeyPatch) -> None:
    app, _ = run(
        monkeypatch,
        {"type": "token", "text": "Half an ans"},
        {"type": "error", "status": 503, "detail": "Try again."},
    )

    assert app.error[0].value == "Try again."
    assert not any("Half" in m.value for m in app.markdown)


def test_answers_cannot_load_images_or_hide_links() -> None:
    text = safe_markdown("![x](http://evil/?q=1) [here](http://evil) <img src=x> $5")

    assert "![" not in text and "](" not in text and "<img" not in text
    assert "\\$5" in text


def test_the_cited_words_are_marked_and_escaped() -> None:
    assert "<mark>30 days</mark>" in highlight("Return in 30 days <b>", "30 days")
    assert "<b>" not in highlight("Return in 30 days <b>", "30 days")


@pytest.mark.parametrize(
    ("category", "response", "problem"),
    [
        ("single_doc", {"abstained": False, "citations": [1], "degraded": []}, None),
        ("single_doc", {"abstained": True, "citations": [], "degraded": []}, "refused"),
        ("single_doc", {"abstained": False, "citations": [], "degraded": []}, "no citations"),
        ("out_of_scope", {"abstained": False, "citations": [], "degraded": []}, "should refuse"),
        ("out_of_scope", {"abstained": True, "citations": [], "degraded": []}, None),
    ],
)
def test_smoke_checks_behaviour(category: str, response: dict[str, Any], problem: str) -> None:
    case = Case.model_validate(
        {"id": "x", "category": category, "question": "q", "reference_answer": "a", "evidence": []}
    )

    found = check(case, response)

    assert found is None if problem is None else problem in str(found)
