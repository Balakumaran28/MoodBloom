"""Local prediction and session history repository backed by SQLite."""

import json
from typing import Any

from core.prediction import EmotionPrediction
from storage.database import DatabaseManager


class HistoryStore:
    """Stores and retrieves MoodBloom sessions and emotion predictions without retaining raw text."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def create_session(self, session_id: str, started_at: str, status: str, consent_given: bool) -> None:
        """Persist a newly started monitoring session."""
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, started_at, ended_at, status, consent_given)
                VALUES (?, ?, NULL, ?, ?)
                """,
                (session_id, started_at, status, int(consent_given)),
            )

    def update_session_status(self, session_id: str, status: str, ended_at: str | None = None) -> None:
        """Update the status and optional end timestamp of an existing session."""
        with self.db.connection() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET status = ?, ended_at = COALESCE(?, ended_at)
                WHERE session_id = ?
                """,
                (status, ended_at, session_id),
            )

    def save_prediction(self, prediction: EmotionPrediction) -> int:
        """Save a prediction record and return its inserted row ID."""
        scores_json = json.dumps(prediction.all_scores, sort_keys=True)
        with self.db.connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    session_id, emotion, confidence, all_scores_json, source, model, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prediction.session_id,
                    prediction.emotion,
                    float(prediction.confidence),
                    scores_json,
                    prediction.source,
                    prediction.model,
                    prediction.timestamp,
                ),
            )
            return int(cursor.lastrowid)

    def get_recent_predictions(
        self,
        limit: int = 50,
        session_id: str | None = None,
    ) -> list[EmotionPrediction]:
        """Return recent predictions ordered from newest to oldest."""
        if limit <= 0:
            return []

        with self.db.connection() as conn:
            if session_id:
                rows = conn.execute(
                    """
                    SELECT session_id, emotion, confidence, all_scores_json, source, model, timestamp
                    FROM predictions
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT session_id, emotion, confidence, all_scores_json, source, model, timestamp
                    FROM predictions
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

        return [self._row_to_prediction(row) for row in rows]

    def count_predictions(self, session_id: str | None = None) -> int:
        """Return total number of stored predictions, optionally filtered by session."""
        with self.db.connection() as conn:
            if session_id:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM predictions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM predictions").fetchone()
        return int(row["cnt"]) if row else 0

    def delete_session(self, session_id: str) -> None:
        """Delete a single session and all of its associated predictions."""
        with self.db.connection() as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def clear_all_history(self) -> dict[str, int]:
        """Delete all stored predictions and sessions. Returns deleted row counts."""
        with self.db.connection() as conn:
            pred_count = conn.execute("DELETE FROM predictions").rowcount
            sess_count = conn.execute("DELETE FROM sessions").rowcount
        return {"predictions_deleted": int(pred_count), "sessions_deleted": int(sess_count)}

    def get_session_summary(self, session_id: str) -> dict[str, Any] | None:
        """Fetch metadata for a specific session."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT session_id, started_at, ended_at, status, consent_given
                FROM sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "session_id": row["session_id"],
            "started_at": row["started_at"],
            "ended_at": row["ended_at"],
            "status": row["status"],
            "consent_given": bool(row["consent_given"]),
        }

    @staticmethod
    def _row_to_prediction(row: Any) -> EmotionPrediction:
        return EmotionPrediction(
            session_id=row["session_id"],
            emotion=row["emotion"],
            confidence=float(row["confidence"]),
            all_scores=json.loads(row["all_scores_json"]),
            source=row["source"],
            model=row["model"],
            timestamp=row["timestamp"],
        )
