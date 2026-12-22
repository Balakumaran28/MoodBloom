"""Core data contract for ML emotion prediction records."""

from dataclasses import dataclass, field
from typing import Any

from core.observation import utc_now_iso


@dataclass(frozen=True)
class EmotionPrediction:
    """Structured emotion classification result from the NLP pipeline."""

    emotion: str
    confidence: float
    model: str
    session_id: str
    source: str
    timestamp: str = field(default_factory=utc_now_iso)
    all_scores: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.emotion, str) or not self.emotion.strip():
            raise ValueError("Predicted emotion must be a non-empty string.")
        if not isinstance(self.confidence, (int, float)) or not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError("Confidence must be a probability between 0.0 and 1.0.")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Model identifier must be a non-empty string.")
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError("session_id must be a non-empty string.")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must be a non-empty string.")
        for label, score in self.all_scores.items():
            if not (0.0 <= float(score) <= 1.0):
                raise ValueError(f"Score for '{label}' must be between 0.0 and 1.0.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the prediction to a dictionary."""
        return {
            "emotion": self.emotion,
            "confidence": round(float(self.confidence), 6),
            "timestamp": self.timestamp,
            "model": self.model,
            "session_id": self.session_id,
            "source": self.source,
            "all_scores": {k: round(float(v), 6) for k, v in self.all_scores.items()},
        }
