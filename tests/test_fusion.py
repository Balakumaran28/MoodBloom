"""Tests for EmotionFusionEngine."""

from datetime import datetime, timedelta, timezone

from core.fusion_engine import EmotionFusionEngine, FusionConfig
from core.prediction import EmotionPrediction


def _ts(offset_sec: int = 0) -> str:
    base = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
    return (base + timedelta(seconds=offset_sec)).isoformat()


def test_fusion_no_signal_when_empty() -> None:
    engine = EmotionFusionEngine()
    fused = engine.fuse(reference_time=_ts(0))
    assert fused.status == "no_signal"
    assert fused.available_sources == ()
    assert fused.emotion == "unavailable"


def test_fusion_text_only_and_face_only() -> None:
    engine = EmotionFusionEngine()
    text_pred = EmotionPrediction(
        emotion="sadness",
        confidence=0.82,
        model="nlp",
        session_id="s1",
        source="approved_text_input",
        timestamp=_ts(0),
        all_scores={"sadness": 0.82, "joy": 0.18},
    )
    assert engine.ingest_prediction(text_pred)
    fused = engine.fuse(reference_time=_ts(2), session_id="s1")
    assert fused.status == "ok"
    assert fused.emotion == "sadness"
    assert fused.available_sources == ("text",)
    assert fused.valence == "negative"


def test_fusion_both_sources_and_contradiction_detection() -> None:
    engine = EmotionFusionEngine(FusionConfig(text_weight=0.6, face_weight=0.4))
    text_pred = EmotionPrediction(
        emotion="sadness",
        confidence=0.80,
        model="nlp",
        session_id="s1",
        source="approved_text_input",
        timestamp=_ts(0),
        all_scores={"sadness": 0.80, "joy": 0.20},
    )
    face_pred = EmotionPrediction(
        emotion="happy",
        confidence=0.75,
        model="vit",
        session_id="s1",
        source="face",
        timestamp=_ts(2),
        all_scores={"happy": 0.75, "sad": 0.25},
    )
    engine.ingest_prediction(text_pred)
    engine.ingest_prediction(face_pred)

    fused = engine.fuse(reference_time=_ts(3), session_id="s1")
    assert fused.status == "ok"
    assert fused.available_sources == ("face", "text")
    assert fused.contradiction_detected is True
    # 0.6*0.80 + 0.4*0.25 = 0.58 sadness vs 0.6*0.20 + 0.4*0.75 = 0.42 joy
    assert fused.emotion == "sadness"


def test_fusion_prevents_duplicates_and_expires_old_signals() -> None:
    engine = EmotionFusionEngine(FusionConfig(time_window_seconds=10.0, min_confidence=0.3))
    pred = EmotionPrediction(
        emotion="joy",
        confidence=0.9,
        model="nlp",
        session_id="s1",
        source="text",
        timestamp=_ts(0),
    )
    assert engine.ingest_prediction(pred) is True
    assert engine.ingest_prediction(pred) is False  # duplicate rejected

    low_conf = EmotionPrediction(
        emotion="anger",
        confidence=0.15,
        model="nlp",
        session_id="s1",
        source="text",
        timestamp=_ts(1),
    )
    assert engine.ingest_prediction(low_conf) is False

    expired = engine.fuse(reference_time=_ts(25))
    assert expired.status == "no_signal"
