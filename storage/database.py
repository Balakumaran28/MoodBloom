"""SQLite database management for MoodBloom local persistence."""

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class DatabaseManager:
    """Thread-safe SQLite database connection and schema manager."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._ensure_parent_dir()
        self._initialize_schema()

    def _ensure_parent_dir(self) -> None:
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a thread-safe SQLite connection with row_factory enabled."""
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _initialize_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    status TEXT NOT NULL,
                    consent_given INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    emotion TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    all_scores_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    model TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_predictions_session_time
                ON predictions (session_id, timestamp DESC);

                CREATE TABLE IF NOT EXISTS fused_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    emotion TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    valence TEXT NOT NULL,
                    available_sources_json TEXT NOT NULL,
                    contributions_json TEXT NOT NULL,
                    contradiction_detected INTEGER NOT NULL DEFAULT 0,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS negative_scores (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    previous_score REAL NOT NULL,
                    current_score REAL NOT NULL,
                    score_change REAL NOT NULL,
                    signal_id TEXT NOT NULL,
                    contributing_emotion TEXT NOT NULL,
                    contributing_confidence REAL NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS watering_calculations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    planned_quantity_ml REAL NOT NULL,
                    adjusted_quantity_ml REAL NOT NULL,
                    reduction_percent REAL NOT NULL,
                    negative_score REAL,
                    pump_duration_seconds REAL,
                    simulation INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS watering_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    command_id TEXT NOT NULL,
                    command TEXT NOT NULL,
                    quantity_ml REAL NOT NULL,
                    duration_seconds REAL NOT NULL,
                    delivered_quantity_ml REAL NOT NULL,
                    status TEXT NOT NULL,
                    simulation INTEGER NOT NULL DEFAULT 1,
                    message TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_emotion_readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    text_result TEXT,
                    vision_result TEXT,
                    aggregated_result TEXT NOT NULL,
                    aggregated_confidence REAL NOT NULL,
                    aggregated_valence TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (username) REFERENCES users(username) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_user_readings_user_time
                ON user_emotion_readings (username, id ASC);

                CREATE TABLE IF NOT EXISTS plant_state (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    current_level INTEGER NOT NULL DEFAULT 1,
                    growth_stage TEXT NOT NULL DEFAULT 'seed',
                    total_growth_points INTEGER NOT NULL DEFAULT 0,
                    current_water_level REAL NOT NULL DEFAULT 75.0,
                    max_water_capacity REAL NOT NULL DEFAULT 100.0,
                    current_growth_score REAL NOT NULL DEFAULT 0.0,
                    awareness_score REAL,
                    regulation_score REAL,
                    reflection_score REAL,
                    resilience_score REAL,
                    consistency_score REAL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_water_consumption_at TEXT NOT NULL,
                    last_automatic_watering_at TEXT,
                    last_manual_watering_at TEXT
                );

                CREATE TABLE IF NOT EXISTS emotional_growth_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    date TEXT NOT NULL,
                    awareness_score REAL,
                    regulation_score REAL,
                    reflection_score REAL,
                    resilience_score REAL,
                    consistency_score REAL,
                    overall_growth_score REAL NOT NULL,
                    growth_points_earned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    UNIQUE(username, date)
                );

                CREATE INDEX IF NOT EXISTS idx_growth_history_user_date
                ON emotional_growth_history (username, date DESC);

                CREATE TABLE IF NOT EXISTS plant_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_key TEXT,
                    event_description TEXT NOT NULL,
                    growth_points INTEGER NOT NULL DEFAULT 0,
                    water_change REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    UNIQUE(username, event_key)
                );

                CREATE INDEX IF NOT EXISTS idx_plant_events_user_time
                ON plant_events (username, id DESC);
                """
            )
