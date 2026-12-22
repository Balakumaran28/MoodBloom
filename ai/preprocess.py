"""Text preprocessing for MoodBloom NLP emotion classification."""

import re
import unicodedata


class TextPreprocessor:
    """Cleans and normalizes user text while preserving emotional cues."""

    _CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
    _URL_RE = re.compile(r"https?://\S+|www\.\S+")
    _WHITESPACE_RE = re.compile(r"\s+")

    def __init__(self, max_chars: int = 2000, strip_urls: bool = True) -> None:
        self.max_chars = max_chars
        self.strip_urls = strip_urls

    def clean(self, text: str) -> str:
        """Normalize unicode, remove control chars/URLs, and collapse whitespace."""
        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        normalized = unicodedata.normalize("NFKC", text)
        cleaned = self._CONTROL_CHARS_RE.sub("", normalized)
        if self.strip_urls:
            cleaned = self._URL_RE.sub("", cleaned)
        cleaned = self._WHITESPACE_RE.sub(" ", cleaned).strip()

        if len(cleaned) > self.max_chars:
            cleaned = cleaned[: self.max_chars].rstrip()
        return cleaned
