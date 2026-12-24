"""Split document text into chunks."""

from typing import Protocol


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
