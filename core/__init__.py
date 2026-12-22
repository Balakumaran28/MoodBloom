"""Core data contracts and decision engines for MoodBloom."""

from core.fusion_engine import (
    EmotionFusionEngine,
    FusedSignal,
    FusionConfig,
    get_emotion_valence,
    normalize_emotion_label,
)
from core.negative_score import NegativeScoreConfig, NegativeScoreEngine, NegativeScoreUpdate
from core.observation import TextObservation, utc_now_iso
from core.prediction import EmotionPrediction
from core.watering_engine import WateringConfig, WateringEngine, WateringInstruction

__all__ = [
    "EmotionFusionEngine",
    "EmotionPrediction",
    "FusedSignal",
    "FusionConfig",
    "NegativeScoreConfig",
    "NegativeScoreEngine",
    "NegativeScoreUpdate",
    "TextObservation",
    "WateringConfig",
    "WateringEngine",
    "WateringInstruction",
    "get_emotion_valence",
    "normalize_emotion_label",
    "utc_now_iso",
]
