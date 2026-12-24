import pytest

from kbqa.chunking import by_headings, fixed_size


def test_short_text_is_one_chunk() -> None:
    assert fixed_size(10, 2)("hello") == ["hello"]


def test_blank_text_has_no_chunks() -> None:
    assert fixed_size(10, 2)("  \n ") == []


def test_chunks_overlap_without_a_tiny_tail() -> None:
    assert fixed_size(4, 1)("abcdefghij") == ["abcd", "defg", "ghij"]


@pytest.mark.parametrize("overlap", [-1, 4, 5])
def test_bad_overlap_raises(overlap: int) -> None:
    with pytest.raises(ValueError):
        fixed_size(4, overlap)


def test_headings_keeps_parents_and_packs_siblings() -> None:
    text = (
        "# Doc\n\nIntro.\n\n## Returns\n\n### Window\n\n30 days.\n\n"
        "### Fee\n\n$6.\n\n---\n\n## Gifts\n\nNo expiry."
    )

    assert by_headings(200, 0)(text) == [
        "# Doc\nIntro.",
        "# Doc\n## Returns\n### Window\n30 days.\n\n### Fee\n$6.",
        "# Doc\n## Gifts\nNo expiry.",
    ]


def test_headings_splits_long_sections_and_plain_text() -> None:
    chunks = by_headings(40, 0)("# Doc\n\n## Long\n\n" + "x" * 90)

    assert all(chunk.startswith("# Doc\n## Long\n") for chunk in chunks)
    assert "".join(chunk.split("\n")[-1] for chunk in chunks) == "x" * 90
    assert by_headings(10, 0)("y" * 15) == ["y" * 10, "y" * 5]
