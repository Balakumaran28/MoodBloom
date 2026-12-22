"""Tests for NegativeScoreEngine."""

from datetime import datetime, timedelta, timezone

from core.fusion_engine import FusedSignal
from core.negative_score import NegativeScoreConfig, NegativeScoreEngine


def _sig(sig_id: str, emotion: str, conf: float, offset_min: int = 0, status: str = "ok") -> FusedSignal:
    ts = (datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=offset_min)).isoformat()
    valence = "negative" if emotion in ("sadness", "anger", "fear", "disgust") else (
        "positive" if emotion in ("joy", "love") else "neutral"
    )
    return FusedSignal(
        signal_id=sig_id,
        status=status,
        emotion=emotion,
        confidence=conf,
        valence=valence,
        available_sources=("text",),
        source_contributions={},
        contradiction_detected=False,
        timestamp=ts,
        session_id="s1",
    )


def test_negative_score_accumulation_recovery_and_bounds() -> None:
    engine = NegativeScoreEngine(NegativeScoreConfig(negative_weight=15.0, positive_weight=10.0, max_score=100.0))
    u1 = engine.update(_sig("sig1", "sadness", 0.8, offset_min=0))
    assert u1.current_score == 12.0  # 15 * 0.8

    # Duplicate signal_id must not inflate score
    u1_dup = engine.update(_sig("sig1", "sadness", 0.8, offset_min=0))
    assert u1_dup.score_change == 0.0
    assert engine.current_score == 12.0

    # Positive signal reduces score
    u2 = engine.update(_sig("sig2", "joy", 0.8, offset_min=1))
    assert u2.current_score < 12.0

    # Lower bound enforced at 0.0
    u3 = engine.update(_sig("sig3", "joy", 1.0, offset_min=2))
    assert u3.current_score == 0.0


def test_negative_score_missing_signal_does_not_penalize() -> None:
    engine = NegativeScoreEngine(initial_score=10.0)
    u = engine.update(_sig("sig_none", "unavailable", 0.0, offset_min=0, status="no_signal"))
    assert u.current_score == 10.0
