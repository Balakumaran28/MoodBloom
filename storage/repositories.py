"""Extended SQLite repositories for fused signals, negative scores, watering, and user readings."""

import hashlib
import hmac
import json
import secrets
import uuid
from typing import Any

from core.fusion_engine import FusedSignal
from core.negative_score import NegativeScoreUpdate
from core.observation import utc_now_iso
from core.watering_engine import WateringInstruction
from storage.database import DatabaseManager


class MoodBloomRepository:
    """Persists and queries Phase 02 pipeline records in SQLite."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def save_fused_signal(self, signal: FusedSignal) -> int:
        with self.db.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO fused_signals (
                    signal_id, session_id, status, emotion, confidence, valence,
                    available_sources_json, contributions_json, contradiction_detected, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal.signal_id,
                    signal.session_id,
                    signal.status,
                    signal.emotion,
                    float(signal.confidence),
                    signal.valence,
                    json.dumps(list(signal.available_sources)),
                    json.dumps(signal.source_contributions),
                    int(signal.contradiction_detected),
                    signal.timestamp,
                ),
            )
            return int(cur.lastrowid)

    def get_recent_fused_signals(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM fused_signals ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "signal_id": r["signal_id"],
                "session_id": r["session_id"],
                "status": r["status"],
                "emotion": r["emotion"],
                "confidence": float(r["confidence"]),
                "valence": r["valence"],
                "available_sources": json.loads(r["available_sources_json"]),
                "contradiction_detected": bool(r["contradiction_detected"]),
                "timestamp": r["timestamp"],
            }
            for r in rows
        ]

    def save_negative_score(self, update: NegativeScoreUpdate) -> int:
        with self.db.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO negative_scores (
                    session_id, previous_score, current_score, score_change,
                    signal_id, contributing_emotion, contributing_confidence, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    update.session_id,
                    float(update.previous_score),
                    float(update.current_score),
                    float(update.score_change),
                    update.signal_id,
                    update.contributing_emotion,
                    float(update.contributing_confidence),
                    update.timestamp,
                ),
            )
            return int(cur.lastrowid)

    def get_recent_negative_scores(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM negative_scores ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_watering_calculation(self, instruction: WateringInstruction) -> int:
        with self.db.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO watering_calculations (
                    session_id, planned_quantity_ml, adjusted_quantity_ml, reduction_percent,
                    negative_score, pump_duration_seconds, simulation, status, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    instruction.session_id,
                    float(instruction.planned_quantity_ml),
                    float(instruction.adjusted_quantity_ml),
                    float(instruction.reduction_percent),
                    instruction.negative_score,
                    instruction.pump_duration_seconds,
                    int(instruction.simulation),
                    instruction.status,
                    instruction.timestamp,
                ),
            )
            return int(cur.lastrowid)

    def get_recent_watering_calculations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM watering_calculations ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_watering_event(
        self,
        session_id: str,
        quantity_ml: float,
        status: str,
        message: str,
        command: str = "WATER",
        duration_seconds: float = 0.0,
        timestamp: str | None = None,
    ) -> int:
        with self.db.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO watering_events (
                    session_id, command_id, command, quantity_ml, duration_seconds,
                    delivered_quantity_ml, status, simulation, message, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    f"w_{uuid.uuid4().hex[:10]}",
                    command,
                    float(quantity_ml),
                    float(duration_seconds),
                    float(quantity_ml),
                    status,
                    0,
                    message,
                    timestamp or utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def get_recent_watering_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM watering_events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_setting(self, key: str, value: Any) -> None:
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), utc_now_iso()),
            )

    def load_setting(self, key: str, default: Any = None) -> Any:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE key = ?",
                (key,),
            ).fetchone()
        return json.loads(row["value_json"]) if row else default

    def clear_all_pipeline_history(self) -> dict[str, int]:
        with self.db.connection() as conn:
            fused = conn.execute("DELETE FROM fused_signals").rowcount
            scores = conn.execute("DELETE FROM negative_scores").rowcount
            calcs = conn.execute("DELETE FROM watering_calculations").rowcount
            events = conn.execute("DELETE FROM watering_events").rowcount
        return {
            "fused_deleted": int(fused),
            "scores_deleted": int(scores),
            "calculations_deleted": int(calcs),
            "events_deleted": int(events),
        }

    # --- User Authentication & Per-User Emotion Readings ---

    @staticmethod
    def _hash_password(password: str, salt: str | None = None) -> str:
        salt_val = salt or secrets.token_hex(16)
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt_val.encode("utf-8"), 120_000
        ).hex()
        return f"{salt_val}${digest}"

    def create_user(self, username: str, password: str) -> None:
        clean_user = username.strip()
        if len(clean_user) < 2:
            raise ValueError("Username must be at least 2 characters.")
        if len(password) < 4:
            raise ValueError("Password must be at least 4 characters.")

        pw_hash = self._hash_password(password)
        with self.db.connection() as conn:
            existing = conn.execute(
                "SELECT 1 FROM users WHERE username = ?", (clean_user,)
            ).fetchone()
            if existing:
                raise ValueError(f"Username '{clean_user}' already exists.")
            conn.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (clean_user, pw_hash, utc_now_iso()),
            )

    def verify_user(self, username: str, password: str) -> bool:
        clean_user = username.strip()
        if not clean_user or not password:
            return False
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT password_hash FROM users WHERE username = ?", (clean_user,)
            ).fetchone()
        if not row:
            return False
        stored = str(row["password_hash"])
        if "$" not in stored:
            return False
        salt, _ = stored.split("$", 1)
        candidate = self._hash_password(password, salt=salt)
        return hmac.compare_digest(stored, candidate)

    def save_user_reading(
        self,
        *,
        username: str,
        text_result: str | None,
        vision_result: str | None,
        aggregated_result: str,
        aggregated_confidence: float,
        aggregated_valence: str,
        mode: str,
        timestamp: str | None = None,
    ) -> int:
        with self.db.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO user_emotion_readings (
                    username, text_result, vision_result, aggregated_result,
                    aggregated_confidence, aggregated_valence, mode, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    username.strip(),
                    text_result,
                    vision_result,
                    aggregated_result,
                    float(aggregated_confidence),
                    aggregated_valence,
                    mode,
                    timestamp or utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def get_user_readings(self, username: str, limit: int = 500) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, username, text_result, vision_result, aggregated_result,
                       aggregated_confidence, aggregated_valence, mode, timestamp
                FROM user_emotion_readings
                WHERE username = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (username.strip(), limit),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    # --- Digital Plant & Emotional Growth Persistence ---

    def get_or_create_plant_state(
        self,
        username: str = "default",
        initial_water: float = 75.0,
        max_water: float = 100.0,
        now_iso: str | None = None,
    ) -> dict[str, Any]:
        clean_user = username.strip() or "default"
        ts = now_iso or utc_now_iso()
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM plant_state WHERE username = ?",
                (clean_user,),
            ).fetchone()
            if row is not None:
                return dict(row)
            conn.execute(
                """
                INSERT INTO plant_state (
                    username, current_level, growth_stage, total_growth_points,
                    current_water_level, max_water_capacity, current_growth_score,
                    created_at, updated_at, last_water_consumption_at
                )
                VALUES (?, 1, 'seed', 0, ?, ?, 0.0, ?, ?, ?)
                """,
                (clean_user, float(initial_water), float(max_water), ts, ts, ts),
            )
            created = conn.execute(
                "SELECT * FROM plant_state WHERE username = ?",
                (clean_user,),
            ).fetchone()
            return dict(created)

    def update_plant_state(self, username: str, **fields: Any) -> dict[str, Any]:
        clean_user = username.strip() or "default"
        if not fields:
            return self.get_or_create_plant_state(clean_user)
        allowed = {
            "current_level",
            "growth_stage",
            "total_growth_points",
            "current_water_level",
            "max_water_capacity",
            "current_growth_score",
            "awareness_score",
            "regulation_score",
            "reflection_score",
            "resilience_score",
            "consistency_score",
            "updated_at",
            "last_water_consumption_at",
            "last_automatic_watering_at",
            "last_manual_watering_at",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_or_create_plant_state(clean_user)
        assignments = ", ".join(f"{col} = ?" for col in updates)
        params = list(updates.values()) + [clean_user]
        with self.db.connection() as conn:
            conn.execute(
                f"UPDATE plant_state SET {assignments} WHERE username = ?",
                params,
            )
            row = conn.execute(
                "SELECT * FROM plant_state WHERE username = ?",
                (clean_user,),
            ).fetchone()
        return dict(row)

    def record_plant_event(
        self,
        *,
        username: str,
        event_type: str,
        event_description: str,
        growth_points: int = 0,
        water_change: float = 0.0,
        event_key: str | None = None,
        created_at: str | None = None,
    ) -> tuple[bool, int | None]:
        """Insert a plant event atomically; returns (False, None) if event_key already exists."""
        clean_user = username.strip() or "default"
        ts = created_at or utc_now_iso()
        with self.db.connection() as conn:
            if event_key is not None:
                existing = conn.execute(
                    "SELECT 1 FROM plant_events WHERE username = ? AND event_key = ?",
                    (clean_user, event_key),
                ).fetchone()
                if existing is not None:
                    return False, None
            cur = conn.execute(
                """
                INSERT INTO plant_events (
                    username, event_type, event_key, event_description,
                    growth_points, water_change, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_user,
                    event_type,
                    event_key,
                    event_description,
                    int(growth_points),
                    float(water_change),
                    ts,
                ),
            )
            return True, int(cur.lastrowid)

    def get_daily_growth_points(self, username: str, date_str: str) -> int:
        clean_user = username.strip() or "default"
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(growth_points), 0) AS total
                FROM plant_events
                WHERE username = ? AND substr(created_at, 1, 10) = ? AND growth_points > 0
                """,
                (clean_user, date_str),
            ).fetchone()
        return int(row["total"]) if row else 0

    def upsert_emotional_growth_history(
        self,
        *,
        username: str,
        date_str: str,
        awareness_score: float | None,
        regulation_score: float | None,
        reflection_score: float | None,
        resilience_score: float | None,
        consistency_score: float | None,
        overall_growth_score: float,
        growth_points_earned: int,
        created_at: str | None = None,
    ) -> None:
        clean_user = username.strip() or "default"
        ts = created_at or utc_now_iso()
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO emotional_growth_history (
                    username, date, awareness_score, regulation_score, reflection_score,
                    resilience_score, consistency_score, overall_growth_score,
                    growth_points_earned, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(username, date) DO UPDATE SET
                    awareness_score = excluded.awareness_score,
                    regulation_score = excluded.regulation_score,
                    reflection_score = excluded.reflection_score,
                    resilience_score = excluded.resilience_score,
                    consistency_score = excluded.consistency_score,
                    overall_growth_score = excluded.overall_growth_score,
                    growth_points_earned = excluded.growth_points_earned
                """,
                (
                    clean_user,
                    date_str,
                    awareness_score,
                    regulation_score,
                    reflection_score,
                    resilience_score,
                    consistency_score,
                    float(overall_growth_score),
                    int(growth_points_earned),
                    ts,
                ),
            )

    def get_plant_history(self, username: str = "default", limit: int = 60) -> dict[str, Any]:
        clean_user = username.strip() or "default"
        with self.db.connection() as conn:
            growth_rows = conn.execute(
                """
                SELECT * FROM emotional_growth_history
                WHERE username = ?
                ORDER BY date DESC
                LIMIT ?
                """,
                (clean_user, limit),
            ).fetchall()
            event_rows = conn.execute(
                """
                SELECT * FROM plant_events
                WHERE username = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (clean_user, limit),
            ).fetchall()
        return {
            "growth_history": [dict(r) for r in reversed(growth_rows)],
            "events": [dict(r) for r in event_rows],
        }
