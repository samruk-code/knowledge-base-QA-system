"""The golden dataset: questions, the evidence that answers them and reference answers."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["single_doc", "multi_doc", "follow_up", "out_of_scope", "exact_term"]


class Evidence(BaseModel):
    """A verbatim quote from a corpus document. Unlike chunk ids, it survives re-chunking."""

    doc: str
    quote: str = Field(min_length=1, max_length=200)  # must fit inside the chunk overlap


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Case(BaseModel):
    id: str
    category: Category
    question: str
    reference_answer: str
    evidence: list[Evidence]  # empty when nothing in the corpus is relevant
    history: list[Turn] = []  # earlier turns of a follow-up
    ci: bool = False  # part of the small subset that gates pull requests

    @property
    def answerable(self) -> bool:
        """False when the right behaviour is to say "I don't know"."""
        return self.category != "out_of_scope"


def load_cases(path: Path) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    cases = [Case.model_validate_json(line) for line in lines if line.strip()]
    if len({case.id for case in cases}) != len(cases):
        raise ValueError(f"duplicate case ids in {path}")
    return cases
