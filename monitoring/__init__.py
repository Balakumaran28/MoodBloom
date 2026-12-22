"""Monitoring and consent management package for MoodBloom."""

from monitoring.input_permissions import ConsentManager, InputValidator, ValidationResult
from monitoring.input_source import InputSource, SourceStatus
from monitoring.keyboard_monitor import ApprovedTextInputSource
from monitoring.session_manager import SessionManager

__all__ = [
    "ApprovedTextInputSource",
    "ConsentManager",
    "InputSource",
    "InputValidator",
    "SessionManager",
    "SourceStatus",
    "ValidationResult",
]
