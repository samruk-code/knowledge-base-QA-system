"""Tokens spent by one question, per model."""

from dataclasses import dataclass, field
from typing import Any

from kbqa.pricing import PRICES, cost_usd


@dataclass(frozen=True)
class Tokens:
    input: int = 0  # not counting cached ones
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0

    def __add__(self, other: Tokens) -> Tokens:
        return Tokens(
            self.input + other.input,
            self.output + other.output,
            self.cache_read + other.cache_read,
            self.cache_write + other.cache_write,
        )


@dataclass
class Usage:
    by_model: dict[str, Tokens] = field(default_factory=dict)

    def add(self, model: str, tokens: Tokens) -> None:
        self.by_model[model] = self.by_model.get(model, Tokens()) + tokens

    def add_response(self, model: str, usage: Any) -> None:
        """`usage` as the API reports it."""
        self.add(
            model,
            Tokens(
                usage.input_tokens,
                usage.output_tokens,
                getattr(usage, "cache_read_input_tokens", 0) or 0,
                getattr(usage, "cache_creation_input_tokens", 0) or 0,
            ),
        )

    def merge(self, other: Usage) -> None:
        for model, tokens in other.by_model.items():
            self.add(model, tokens)

    @property
    def input_tokens(self) -> int:
        """The whole prompt, cached or not."""
        return sum(t.input + t.cache_read + t.cache_write for t in self.by_model.values())

    @property
    def output_tokens(self) -> int:
        return sum(t.output for t in self.by_model.values())

    @property
    def cache_read_tokens(self) -> int:
        return sum(t.cache_read for t in self.by_model.values())

    @property
    def cost_usd(self) -> float:
        """A model without a price, which only a server-side fallback can bring in, is
        charged at the highest one, so that no call counts as free."""
        total = 0.0
        for model, t in self.by_model.items():
            priced = model if model in PRICES else max(PRICES, key=lambda m: PRICES[m][1])
            cost = cost_usd(priced, t.input, t.output, t.cache_read, t.cache_write)
            total += cost or 0.0
        return total
