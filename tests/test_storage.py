"""Tests for SQLite storage and privacy-preserving prediction history."""

import sqlite3
from pathlib import Path

from core.prediction import EmotionPrediction
from storage.database import DatabaseManager
from storage.history import HistoryStore


def test_history_store_saves_and_clears_without_raw_text(tmp_path: Path) -> None:
    db_path = tmp_path / "test_moodbloom.db"
    db = DatabaseManager(db_path)
    store = HistoryStore(db)

    store.create_session("sess_001", "2026-12-14T10:00:00+00:00", "active", True)

    pred1 = EmotionPrediction(
        emotion="joy",
        confidence=0.91,
        model="test-model",
        session_id="sess_001",
        source="approved_text_input",
        timestamp="2026-12-14T10:01:00+00:00",
        all_scores={"joy": 0.91, "neutral": 0.09},
    )
    pred2 = EmotionPrediction(
        emotion="sadness",
        confidence=0.82,
        model="test-model",
        session_id="sess_001",
        source="approved_text_input",
        timestamp="2026-12-14T10:02:00+00:00",
        all_scores={"sadness": 0.82, "neutral": 0.18},
    )

    store.save_prediction(pred1)
    store.save_prediction(pred2)

    assert store.count_predictions("sess_001") == 2
    recent = store.get_recent_predictions(limit=10)
    assert len(recent) == 2
    assert recent[0].emotion == "sadness"
    assert recent[1].emotion == "joy"

    # Verify predictions table has no raw text column
    conn = sqlite3.connect(str(db_path))
    cols = [row[1] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()]
    conn.close()
    assert "text" not in cols
    assert "raw_text" not in cols

    deleted = store.clear_all_history()
    assert deleted["predictions_deleted"] == 2
    assert deleted["sessions_deleted"] == 1
    assert store.count_predictions() == 0


def test_users_and_user_emotion_readings(tmp_path: Path) -> None:
    from storage.repositories import MoodBloomRepository

    db = DatabaseManager(tmp_path / "users_test.db")
    repo = MoodBloomRepository(db)

    repo.create_user("alice", "secret123")
    assert repo.verify_user("alice", "secret123") is True
    assert repo.verify_user("alice", "wrongpass") is False

    # General mode (both)
    repo.save_user_reading(
        username="alice",
        text_result="joy",
        vision_result="happy",
        aggregated_result="joy",
        aggregated_confidence=0.88,
        aggregated_valence="positive",
        mode="both",
    )
    # Face-only mode (text_result must be NULL)
    repo.save_user_reading(
        username="alice",
        text_result=None,
        vision_result="neutral",
        aggregated_result="neutral",
        aggregated_confidence=0.70,
        aggregated_valence="neutral",
        mode="face_only",
    )
    # Text-only mode (vision_result must be NULL)
    repo.save_user_reading(
        username="alice",
        text_result="sadness",
        vision_result=None,
        aggregated_result="sadness",
        aggregated_confidence=0.82,
        aggregated_valence="negative",
        mode="text_only",
    )

    readings = repo.get_user_readings("alice")
    assert len(readings) == 3
    assert readings[0]["text_result"] == "joy" and readings[0]["vision_result"] == "happy"
    assert readings[1]["text_result"] is None and readings[1]["vision_result"] == "neutral"
    assert readings[2]["text_result"] == "sadness" and readings[2]["vision_result"] is None
