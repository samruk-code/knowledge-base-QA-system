from types import SimpleNamespace
from typing import Any, cast

import anthropic
import httpx2
import pytest

from kbqa.agent.usage import Usage
from kbqa.guardrails import has_control_characters, in_scope, redact


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Mail jo.doe+x@example.co.uk.", "email"),
        ("Call (415) 555-2671 today", "phone number"),
        ("Call +44 20 7946 0958 today", "phone number"),
        ("Card 4111 1111 1111 1111 please", "card number"),
        ("My SSN is 123-45-6789", "social security number"),
    ],
)
def test_personal_data_is_redacted(text: str, kind: str) -> None:
    assert f"[redacted {kind}]" in redact(text)
    assert not any(c.isdigit() for c in redact(text))


@pytest.mark.parametrize(
    "text",
    [
        "Write to support@mansfashion.example or privacy@mansfashion.example.",
        "Call 1-800-555-0142 or (800) 555-0142.",
        "SKU MF-TS-1001-3P costs $1,299.00 until 2027-01-31.",
        "Order 1234567890 of 2026-11-01 to 2026-12-24.",
        "Order number 1234 5678 9012 3456 is not a card.",  # fails the Luhn check
    ],
)
def test_store_facts_are_left_alone(text: str) -> None:
    assert redact(text) == text


def test_control_characters() -> None:
    assert has_control_characters("a\x00b")
    assert not has_control_characters("a\n\tb")


def test_a_failed_scope_check_allows_the_question() -> None:
    def parse(**kwargs: Any) -> None:
        raise anthropic.APITimeoutError(httpx2.Request("POST", "https://api.anthropic.com"))

    client = SimpleNamespace(messages=SimpleNamespace(parse=parse))
    assert in_scope(cast(anthropic.Anthropic, client), "m", "Hi?", Usage())
