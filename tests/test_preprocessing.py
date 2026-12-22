"""Tests for NLP text preprocessing."""

import pytest

from ai.preprocess import TextPreprocessor


def test_clean_normalizes_whitespace_and_urls() -> None:
    prep = TextPreprocessor(max_chars=100, strip_urls=True)
    raw = "  Hello\x00   world!\nCheck https://example.com/test  today.  "
    assert prep.clean(raw) == "Hello world! Check today."


def test_clean_truncates_to_max_chars() -> None:
    prep = TextPreprocessor(max_chars=10)
    assert prep.clean("0123456789abcdef") == "0123456789"


def test_clean_rejects_non_string() -> None:
    prep = TextPreprocessor()
    with pytest.raises(TypeError):
        prep.clean(12345)  # type: ignore[arg-type]
