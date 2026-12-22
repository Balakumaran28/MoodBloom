"""Abstract input source interface for permitted MoodBloom signal collectors."""

from abc import ABC, abstractmethod
from enum import Enum


class SourceStatus(str, Enum):
    """Lifecycle states of a permitted monitoring input source."""

    IDLE = "idle"
    ACTIVE = "active"
    PAUSED = "paused"
    STOPPED = "stopped"


class InputSource(ABC):
    """Abstract base class for explicitly permitted MoodBloom input adapters."""

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Unique identifier for this input source (e.g., 'approved_text_input')."""

    @abstractmethod
    def start(self, session_id: str) -> None:
        """Activate collection for the given session_id."""

    @abstractmethod
    def stop(self) -> None:
        """Stop collection and release any active resources."""

    @abstractmethod
    def pause(self) -> None:
        """Temporarily pause collection while preserving session state."""

    @abstractmethod
    def resume(self) -> None:
        """Resume collection after a pause."""

    @abstractmethod
    def get_status(self) -> SourceStatus:
        """Return the current lifecycle status of this input source."""
