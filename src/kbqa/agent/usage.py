"""Tokens spent by one question, per model."""

from dataclasses import dataclass, field


@dataclass
class Usage:
    by_model: dict[str, tuple[int, int]] = field(default_factory=dict)  # (input, output)

    def add(self, model: str, input_tokens: int, output_tokens: int) -> None:
        old_input, old_output = self.by_model.get(model, (0, 0))
        self.by_model[model] = (old_input + input_tokens, old_output + output_tokens)

    @property
    def input_tokens(self) -> int:
        return sum(tokens for tokens, _ in self.by_model.values())

    @property
    def output_tokens(self) -> int:
        return sum(tokens for _, tokens in self.by_model.values())
