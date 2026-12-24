import pytest

from kbqa.chunking import fixed_size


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
