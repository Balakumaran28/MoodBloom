"""Explainable multimodal emotion fusion engine for MoodBloom."""

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from core.observation import utc_now_iso
from core.prediction import EmotionPrediction


EMOTION_NORMALIZATION_MAP: dict[str, str] = {
    "happy": "joy",
    "joy": "joy",
    "love": "love",
    "sad": "sadness",
    "sadness": "sadness",
    "angry": "anger",
    "anger": "anger",
    "fear": "fear",
    "disgust": "disgust",
    "surprise": "surprise",
    "neutral": "neutral",
}

NEGATIVE_EMOTIONS = frozenset({"sadness", "anger", "fear", "disgust"})
POSITIVE_EMOTIONS = frozenset({"joy", "love"})


def normalize_emotion_label(label: str) -> str:
    """Normalize text and facial-expression labels to canonical MoodBloom categories."""
    cleaned = label.strip().lower()
    return EMOTION_NORMALIZATION_MAP.get(cleaned, cleaned)


def get_emotion_valence(emotion: str) -> str:
    """Return 'negative', 'positive', or 'neutral' for a canonical emotion label."""
    norm = normalize_emotion_label(emotion)
    if norm in NEGATIVE_EMOTIONS:
        return "negative"
    if norm in POSITIVE_EMOTIONS:
        return "positive"
    return "neutral"


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


@dataclass(frozen=True)
class FusionConfig:
    """Configurable parameters for the EmotionFusionEngine."""

    text_weight: float = 0.60
    face_weight: float = 0.40
    min_confidence: float = 0.25
    time_window_seconds: float = 30.0


@dataclass(frozen=True)
class FusedSignal:
    """Structured output produced by combining available text and facial predictions."""

    signal_id: str
    status: str  # "ok" or "no_signal"
    emotion: str
    confidence: float
    valence: str  # "negative", "positive", "neutral", or "none"
    available_sources: tuple[str, ...]
    source_contributions: dict[str, dict[str, float | str]]
    contradiction_detected: bool
    timestamp: str = field(default_factory=utc_now_iso)
    session_id: str = "standalone"

    def to_dict(self) -> dict:
        return {
            "signal_id": self.signal_id,
            "status": self.status,
            "emotion": self.emotion,
            "confidence": round(self.confidence, 6),
            "valence": self.valence,
            "available_sources": list(self.available_sources),
            "source_contributions": self.source_contributions,
            "contradiction_detected": self.contradiction_detected,
            "timestamp": self.timestamp,
            "session_id": self.session_id,
        }


class EmotionFusionEngine:
    """Combines text and facial-expression predictions into an explainable signal."""

    def __init__(self, config: FusionConfig | None = None) -> None:
        self.config = config or FusionConfig()
        self._latest_by_source: dict[str, EmotionPrediction] = {}
        self._seen_fingerprints: set[tuple[str, str, str, float]] = set()

    def reset(self) -> None:
        """Clear buffered source observations and duplicate fingerprints."""
        self._latest_by_source.clear()
        self._seen_fingerprints.clear()

    def clear_source(self, source: str) -> None:
        """Remove the latest observation for a specific canonical source (e.g., 'face')."""
        canon = self._canonical_source(source)
        self._latest_by_source.pop(canon, None)

    @staticmethod
    def _canonical_source(source: str) -> str:
        s = source.strip().lower()
        if s in ("approved_text_input", "background_keyboard", "direct_api", "text"):
            return "text"
        if s in ("face", "camera", "webcam", "facial_expression"):
            return "face"
        return s

    def ingest_prediction(self, prediction: EmotionPrediction) -> bool:
        """Accept a new prediction if it is not a duplicate and meets confidence threshold.

        Returns True if accepted, False if ignored (duplicate or below threshold).
        """
        src = self._canonical_source(prediction.source)
        fingerprint = (
            src,
            prediction.timestamp,
            normalize_emotion_label(prediction.emotion),
            round(float(prediction.confidence), 4),
        )
        if fingerprint in self._seen_fingerprints:
            return False

        self._seen_fingerprints.add(fingerprint)
        if float(prediction.confidence) < self.config.min_confidence:
            return False

        existing = self._latest_by_source.get(src)
        if existing is None or _parse_iso(prediction.timestamp) >= _parse_iso(existing.timestamp):
            self._latest_by_source[src] = prediction
        return True

    def fuse(
        self,
        reference_time: str | None = None,
        session_id: str = "standalone",
    ) -> FusedSignal:
        """Compute the current fused signal from active sources within the time window."""
        now_dt = _parse_iso(reference_time) if reference_time else datetime.now(timezone.utc)
        active: dict[str, EmotionPrediction] = {}

        for src, pred in list(self._latest_by_source.items()):
            age_seconds = abs((now_dt - _parse_iso(pred.timestamp)).total_seconds())
            if age_seconds <= self.config.time_window_seconds:
                active[src] = pred

        if not active:
            return FusedSignal(
                signal_id=f"sig_{uuid.uuid4().hex[:12]}",
                status="no_signal",
                emotion="unavailable",
                confidence=0.0,
                valence="none",
                available_sources=(),
                source_contributions={},
                contradiction_detected=False,
                timestamp=now_dt.isoformat(),
                session_id=session_id,
            )

        raw_weights = {
            "text": max(0.0, self.config.text_weight),
            "face": max(0.0, self.config.face_weight),
        }
        active_weight_sum = sum(raw_weights.get(src, 1.0) for src in active)
        if active_weight_sum <= 0.0:
            active_weight_sum = float(len(active))
            norm_weights = {src: 1.0 / active_weight_sum for src in active}
        else:
            norm_weights = {src: raw_weights.get(src, 1.0) / active_weight_sum for src in active}

        combined_scores: dict[str, float] = {}
        contributions: dict[str, dict[str, float | str]] = {}
        valences: set[str] = set()

        for src, pred in active.items():
            w = norm_weights[src]
            norm_top = normalize_emotion_label(pred.emotion)
            valences.add(get_emotion_valence(norm_top))
            contributions[src] = {
                "emotion": norm_top,
                "confidence": round(float(pred.confidence), 4),
                "weight": round(w, 4),
                "timestamp": pred.timestamp,
            }

            if pred.all_scores:
                for lbl, score in pred.all_scores.items():
                    canon = normalize_emotion_label(lbl)
                    combined_scores[canon] = combined_scores.get(canon, 0.0) + w * float(score)
            else:
                combined_scores[norm_top] = combined_scores.get(norm_top, 0.0) + w * float(pred.confidence)

        top_emotion = max(combined_scores, key=combined_scores.__getitem__)
        top_confidence = min(1.0, max(0.0, combined_scores[top_emotion]))
        contradiction = "positive" in valences and "negative" in valences

        return FusedSignal(
            signal_id=f"sig_{uuid.uuid4().hex[:12]}",
            status="ok",
            emotion=top_emotion,
            confidence=top_confidence,
            valence=get_emotion_valence(top_emotion),
            available_sources=tuple(sorted(active.keys())),
            source_contributions=contributions,
            contradiction_detected=contradiction,
            timestamp=now_dt.isoformat(),
            session_id=session_id,
        )
