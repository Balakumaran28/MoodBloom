"""Centralized configuration settings for MoodBloom (Phase 02 complete software)."""

from dataclasses import dataclass, field
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"


@dataclass(frozen=True)
class AppSettings:
    """Application-wide configuration for MoodBloom."""

    app_name: str = "MoodBloom"
    app_version: str = "0.2.0-software-complete"

    # Local Trained Models (Milestone 01 Text & Milestone 03 Vision MobileNetV2)
    text_model_dir: Path = field(default_factory=lambda: MODELS_DIR / "Text" / "Milestone_01")
    vision_model_dir: Path = field(default_factory=lambda: MODELS_DIR / "Vision" / "Milestone_03")
    model_name: str = "milestone01_tfidf_logreg"
    vision_model_name: str = "milestone03_mobilenetv2"
    max_sequence_length: int = 128
    min_text_length: int = 3
    max_text_length: int = 2000
    retain_raw_text: bool = False  # Privacy-first: do not persist raw text
    device: str = "cpu"

    # Webcam / Vision Sampling
    camera_index: int = 0
    camera_sample_interval_seconds: float = 3.0

    # Emotion Fusion
    text_fusion_weight: float = 0.60
    face_fusion_weight: float = 0.40
    fusion_min_confidence: float = 0.25
    fusion_time_window_seconds: float = 120.0

    # Cumulative Negative Score
    score_min: float = 0.0
    score_max: float = 100.0
    score_negative_weight: float = 12.0
    score_positive_weight: float = 8.0
    score_neutral_recovery_weight: float = 2.0
    score_decay_per_minute: float = 0.05

    # Watering Plan & Physical Safety
    plant_name: str = "Indoor Potted Flower"
    planned_watering_ml: float = 100.0
    watering_score_threshold: float = 20.0
    watering_base_reduction_pct: float = 25.0
    watering_max_reduction_pct: float = 40.0
    watering_min_safe_ml: float = 40.0
    watering_max_safe_ml: float = 250.0
    pump_flow_rate_ml_per_sec: float | None = 5.0
    max_pump_duration_seconds: float = 60.0

    # Audio Feedback (90-second observation window)
    audio_enabled: bool = True
    audio_volume: int = 50
    audio_window_seconds: float = 90.0

    # Storage & UI
    db_path: Path = field(default_factory=lambda: DATA_DIR / "moodbloom.db")
    emotion_log_path: Path = field(default_factory=lambda: DATA_DIR / "emotion_log.log")
    emotion_log_interval_seconds: float = 60.0
    keyboard_flush_interval_seconds: float = 15.0
    ui_poll_interval_ms: int = 100
    recent_history_limit: int = 50


DEFAULT_SETTINGS = AppSettings()
