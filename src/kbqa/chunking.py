"""Split document text into chunks."""

import re
from itertools import groupby
from typing import Literal, Protocol

Strategy = Literal["fixed", "headings"]

HEADING = re.compile(r"^(#{1,6}) +(.+)$", re.MULTILINE)


class Chunker(Protocol):
    def __call__(self, text: str) -> list[str]: ...


def fixed_size(size: int, overlap: int) -> Chunker:
    """Chunks of `size` characters, each repeating the last `overlap` of the one before."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    def chunk(text: str) -> list[str]:
        text = text.strip()
        chunks = []
        for start in range(0, len(text), size - overlap):
            chunks.append(text[start : start + size])
            if start + size >= len(text):
                break
        return chunks

    return chunk


def _sections(text: str) -> list[tuple[list[str], str]]:
    """(heading lines from the top level down, body) for every heading that has a body."""
    matches = list(HEADING.finditer(text))
    ends = [match.start() for match in matches] + [len(text)]
    sections = [([], text[: ends[0]])]
    path: list[re.Match[str]] = []
    for match, end in zip(matches, ends[1:], strict=True):
        path = [m for m in path if len(m[1]) < len(match[1])] + [match]
        sections.append(([m[0].strip() for m in path], text[match.end() : end]))
    # Horizontal rules separate sections in Markdown and carry no meaning.
    cleaned = [(p, re.sub(r"^---+$", "", body, flags=re.MULTILINE).strip()) for p, body in sections]
    return [(p, body) for p, body in cleaned if body]


def by_headings(size: int, overlap: int) -> Chunker:
    """Split at Markdown headings, and repeat the parent headings at the top of each chunk.

    Neighbouring sections under the same second-level heading share a chunk while they fit in
    `size` characters. A longer section is split with `fixed_size`.
    """
    split = fixed_size(size, overlap)

    def chunk(text: str) -> list[str]:
        chunks = []
        for parents, group in groupby(_sections(text.strip()), key=lambda s: s[0][:2]):
            header = "\n".join(parents)
            packed = ""
            for path, body in group:
                section = "\n".join([*path[2:], body])
                if packed and len(header) + len(packed) + len(section) + 3 <= size:
                    packed += "\n\n" + section
                    continue
                if packed:
                    chunks.append(f"{header}\n{packed}".strip())
                if len(header) + len(section) + 1 <= size:
                    packed = section
                else:
                    chunks += [f"{header}\n{part}".strip() for part in split(section)]
                    packed = ""
            if packed:
                chunks.append(f"{header}\n{packed}".strip())
        return chunks

    return chunk


def make_chunker(strategy: Strategy, size: int, overlap: int) -> Chunker:
    return {"fixed": fixed_size, "headings": by_headings}[strategy](size, overlap)
