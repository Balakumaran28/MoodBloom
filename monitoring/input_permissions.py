"""Consent management and sensitive-input filtering for MoodBloom."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ValidationResult:
    """Result of checking whether a text input is eligible for observation."""

    is_valid: bool
    reason: str = ""


class ConsentManager:
    """Tracks explicit user consent for a monitoring session."""

    PRIVACY_NOTICE = (
        "MoodBloom Privacy & Monitoring Notice:\n"
        "• Only text you explicitly enter into MoodBloom's permitted input area is analysed.\n"
        "• No global keylogging, clipboard capture, or background app scraping is performed.\n"
        "• All NLP emotion classification runs locally on your device.\n"
        "• Raw text is NOT saved to disk; only predicted emotion labels, confidence scores, "
        "and timestamps are stored in local history.\n"
        "• Predictions are experimental computational estimates, not clinical or psychological assessments."
    )

    def __init__(self) -> None:
        self._consent_granted = False

    @property
    def is_granted(self) -> bool:
        return self._consent_granted

    def grant_consent(self) -> None:
        self._consent_granted = True

    def revoke_consent(self) -> None:
        self._consent_granted = False


class InputValidator:
    """Validates text eligibility and excludes obvious sensitive credentials or secrets."""

    _SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("credential_assignment", re.compile(r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|token)\s*[:=]\s*\S+")),
        ("bearer_token", re.compile(r"(?i)\bbearer\s+[a-z0-9\-._~+/]+=*")),
        ("api_key_prefix", re.compile(r"\b(sk-[a-zA-Z0-9]{16,}|ghp_[a-zA-Z0-9]{20,}|AKIA[0-9A-Z]{16})\b")),
        ("card_number_like", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
    )

    def __init__(self, min_length: int = 3, max_length: int = 2000) -> None:
        self.min_length = min_length
        self.max_length = max_length

    def validate(self, text: str) -> ValidationResult:
        """Return whether the text is safe and eligible for emotion analysis."""
        if not isinstance(text, str):
            return ValidationResult(False, "Input must be a string.")

        stripped = text.strip()
        if len(stripped) < self.min_length:
            return ValidationResult(False, f"Text must be at least {self.min_length} characters.")
        if len(stripped) > self.max_length:
            return ValidationResult(False, f"Text exceeds maximum length of {self.max_length} characters.")

        for name, pattern in self._SENSITIVE_PATTERNS:
            if pattern.search(stripped):
                return ValidationResult(False, f"Blocked sensitive pattern ({name}).")

        return ValidationResult(True, "ok")
