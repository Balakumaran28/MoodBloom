"""Core data contract for text observations collected by permitted input sources."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TextObservation:
    """Structured observation produced by an approved InputSource."""

    text: str
    source: str
    session_id: str
    timestamp: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Observation text must be a non-empty string.")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("Observation source must be a non-empty string.")
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError("Observation session_id must be a non-empty string.")
        if not isinstance(self.timestamp, str) or not self.timestamp.strip():
            raise ValueError("Observation timestamp must be a non-empty string.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the observation to a dictionary."""
        return {
            "text": self.text,
            "timestamp": self.timestamp,
            "source": self.source,
            "session_id": self.session_id,
        }
