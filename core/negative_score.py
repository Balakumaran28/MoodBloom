"""Deterministic cumulative negative-score engine for MoodBloom.

NOTE: This score is an experimental computational metric used solely to drive
MoodBloom's plant-watering experiment. It is NOT a psychological or clinical
measurement of a person's emotional state or mental health.
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone

from core.fusion_engine import FusedSignal, get_emotion_valence
from core.observation import utc_now_iso


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


@dataclass(frozen=True)
class NegativeScoreConfig:
    """Configurable parameters for the NegativeScoreEngine."""

    min_score: float = 0.0
    max_score: float = 100.0
    negative_weight: float = 12.0
    positive_weight: float = 8.0
    neutral_recovery_weight: float = 2.0
    min_confidence: float = 0.25
    decay_rate_per_minute: float = 0.05  # Exponential recovery toward 0 over time


@dataclass(frozen=True)
class NegativeScoreUpdate:
    """Immutable record of a negative-score state transition."""

    previous_score: float
    current_score: float
    score_change: float
    signal_id: str
    contributing_emotion: str
    contributing_confidence: float
    session_id: str
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict:
        return {
            "previous_score": round(self.previous_score, 4),
            "current_score": round(self.current_score, 4),
            "score_change": round(self.score_change, 4),
            "signal_id": self.signal_id,
            "contributing_emotion": self.contributing_emotion,
            "contributing_confidence": round(self.contributing_confidence, 4),
            "session_id": self.session_id,
            "timestamp": self.timestamp,
        }


class NegativeScoreEngine:
    """Maintains an experimental cumulative negative score with decay and bounds."""

    def __init__(self, config: NegativeScoreConfig | None = None, initial_score: float = 0.0) -> None:
        self.config = config or NegativeScoreConfig()
        self._score = self._clamp(initial_score)
        self._last_update_dt: datetime | None = None
        self._processed_signal_ids: set[str] = set()

    @property
    def current_score(self) -> float:
        return self._score

    def _clamp(self, value: float) -> float:
        return max(self.config.min_score, min(self.config.max_score, float(value)))

    def reset(self, score: float = 0.0) -> None:
        self._score = self._clamp(score)
        self._last_update_dt = None
        self._processed_signal_ids.clear()

    def update(self, signal: FusedSignal) -> NegativeScoreUpdate:
        """Update the cumulative negative score from a FusedSignal deterministically."""
        if signal.signal_id in self._processed_signal_ids:
            return NegativeScoreUpdate(
                previous_score=self._score,
                current_score=self._score,
                score_change=0.0,
                signal_id=signal.signal_id,
                contributing_emotion=signal.emotion,
                contributing_confidence=signal.confidence,
                session_id=signal.session_id,
                timestamp=signal.timestamp,
            )

        self._processed_signal_ids.add(signal.signal_id)
        prev_score = self._score
        signal_dt = _parse_iso(signal.timestamp)

        # 1. Time-based decay toward min_score
        decayed_score = prev_score
        if self._last_update_dt is not None and self.config.decay_rate_per_minute > 0.0:
            elapsed_minutes = max(0.0, (signal_dt - self._last_update_dt).total_seconds() / 60.0)
            if elapsed_minutes > 0.0:
                decayed_score = prev_score * math.exp(-self.config.decay_rate_per_minute * elapsed_minutes)

        # 2. Signal contribution
        delta = 0.0
        if signal.status == "ok" and signal.confidence >= self.config.min_confidence:
            valence = get_emotion_valence(signal.emotion)
            if valence == "negative":
                delta = self.config.negative_weight * float(signal.confidence)
            elif valence == "positive":
                delta = -self.config.positive_weight * float(signal.confidence)
            else:
                delta = -self.config.neutral_recovery_weight * float(signal.confidence)

        new_score = self._clamp(decayed_score + delta)
        self._score = new_score
        self._last_update_dt = signal_dt

        return NegativeScoreUpdate(
            previous_score=round(prev_score, 4),
            current_score=round(new_score, 4),
            score_change=round(new_score - prev_score, 4),
            signal_id=signal.signal_id,
            contributing_emotion=signal.emotion,
            contributing_confidence=float(signal.confidence),
            session_id=signal.session_id,
            timestamp=signal.timestamp,
        )
