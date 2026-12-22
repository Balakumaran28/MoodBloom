"""Application controller connecting monitoring, NLP, Vision, Fusion, Score, Watering, and Digital Plant."""

from datetime import datetime
import queue
import threading
from typing import Any

from ai.predict import EmotionClassifier
from ai.vision.camera import CameraError, WebcamCapture
from ai.vision.keras_predictor import KerasFacialExpressionClassifier
from app.workers import (
    MinuteLogWorker,
    ModelLoadWorker,
    PredictionWorker,
    VisionModelLoadWorker,
    VisionWorker,
    WorkerEvent,
)
from config.settings import AppSettings, DEFAULT_SETTINGS
from core.audio_feedback_controller import AudioFeedbackController
from core.emotional_growth_engine import EmotionalGrowthEngine
from core.fusion_engine import EmotionFusionEngine, FusedSignal, FusionConfig
from core.negative_score import NegativeScoreConfig, NegativeScoreEngine, NegativeScoreUpdate
from core.observation import TextObservation
from core.prediction import EmotionPrediction
from core.watering_engine import WateringConfig, WateringEngine, WateringInstruction
from services.audio_service import AudioService
from monitoring.input_permissions import ConsentManager, InputValidator
from monitoring.input_source import SourceStatus
from monitoring.keyboard_monitor import ApprovedTextInputSource, BackgroundKeyboardMonitor
from monitoring.session_manager import SessionManager
from storage.database import DatabaseManager
from storage.history import HistoryStore
from storage.repositories import MoodBloomRepository


class MoodBloomController:
    """Coordinates all MoodBloom software modules and background workers."""

    def __init__(self, settings: AppSettings = DEFAULT_SETTINGS) -> None:
        self.settings = settings
        self.ui_queue: queue.Queue[WorkerEvent] = queue.Queue()
        self.observation_queue: queue.Queue[TextObservation] = queue.Queue()

        self.db_manager = DatabaseManager(settings.db_path)
        self.history_store = HistoryStore(self.db_manager)
        self.repository = MoodBloomRepository(self.db_manager)

        self.consent_manager = ConsentManager()
        self.validator = InputValidator(
            min_length=settings.min_text_length,
            max_length=settings.max_text_length,
        )
        self.input_source = ApprovedTextInputSource(
            observation_queue=self.observation_queue,
            validator=self.validator,
        )
        self.session_manager = SessionManager(
            input_source=self.input_source,
            consent_manager=self.consent_manager,
            history_store=self.history_store,
        )
        self.keyboard_monitor = BackgroundKeyboardMonitor(
            observation_queue=self.observation_queue,
            validator=self.validator,
            session_id_provider=lambda: self.session_manager.session_id,
            is_active_provider=lambda: self.session_manager.status == SourceStatus.ACTIVE,
            on_observation_callback=self.session_manager.record_observation,
            flush_interval_seconds=settings.keyboard_flush_interval_seconds,
        )

        # AI/ML Modules (Local Milestone 01 Text & Milestone 03 Vision MobileNetV2)
        self.classifier = EmotionClassifier(
            model_dir=settings.text_model_dir,
            model_name=settings.model_name,
            device=settings.device,
            max_length=settings.max_sequence_length,
        )
        self.vision_classifier = KerasFacialExpressionClassifier(
            artifact_dir=settings.vision_model_dir,
            model_name=settings.vision_model_name,
        )
        self.webcam = WebcamCapture(camera_index=settings.camera_index)

        # Core Decision Engines
        self.fusion_engine = EmotionFusionEngine(
            FusionConfig(
                text_weight=settings.text_fusion_weight,
                face_weight=settings.face_fusion_weight,
                min_confidence=settings.fusion_min_confidence,
                time_window_seconds=settings.fusion_time_window_seconds,
            )
        )
        self.negative_score_engine = NegativeScoreEngine(
            NegativeScoreConfig(
                min_score=settings.score_min,
                max_score=settings.score_max,
                negative_weight=settings.score_negative_weight,
                positive_weight=settings.score_positive_weight,
                neutral_recovery_weight=settings.score_neutral_recovery_weight,
                decay_rate_per_minute=settings.score_decay_per_minute,
            )
        )
        self.watering_engine = WateringEngine(
            WateringConfig(
                plant_name=settings.plant_name,
                planned_quantity_ml=settings.planned_watering_ml,
                score_threshold=settings.watering_score_threshold,
                base_reduction_percent=settings.watering_base_reduction_pct,
                max_reduction_percent=settings.watering_max_reduction_pct,
                min_safe_quantity_ml=settings.watering_min_safe_ml,
                max_safe_quantity_ml=settings.watering_max_safe_ml,
                pump_flow_rate_ml_per_sec=settings.pump_flow_rate_ml_per_sec,
                max_pump_duration_seconds=settings.max_pump_duration_seconds,
                simulation=True,
            )
        )

        # Audio Feedback Controller (90-second window)
        audio_prefs = self.repository.load_setting(
            "audio_preferences",
            {"enabled": settings.audio_enabled, "volume": settings.audio_volume},
        )
        self.audio_service = AudioService()
        self.audio_controller = AudioFeedbackController(
            audio_service=self.audio_service,
            window_seconds=settings.audio_window_seconds,
            enabled=bool(audio_prefs.get("enabled", settings.audio_enabled)),
            volume=int(audio_prefs.get("volume", settings.audio_volume)),
        )
        self.growth_engine = EmotionalGrowthEngine(self.repository)

        # Latest pipeline state
        self.monitoring_mode: str = "idle"
        self.latest_fused: FusedSignal | None = None
        self.latest_score_update: NegativeScoreUpdate | None = None
        self.latest_watering: WateringInstruction | None = self.watering_engine.calculate(0.0)

        # Worker threads
        self._stop_event = threading.Event()
        self._vision_stop_event = threading.Event()
        self._minute_log_stop_event = threading.Event()
        self._prediction_worker: PredictionWorker | None = None
        self._model_worker: ModelLoadWorker | None = None
        self._vision_model_worker: VisionModelLoadWorker | None = None
        self._vision_worker: VisionWorker | None = None
        self._minute_log_worker: MinuteLogWorker | None = None

    def start_background_services(self, load_vision: bool = False) -> None:
        """Start background NLP (and optionally Vision) model loaders and workers."""
        if not self.classifier.is_loaded and self._model_worker is None:
            self._model_worker = ModelLoadWorker(self.classifier, self.ui_queue)
            self._model_worker.start()

        if load_vision and not self.vision_classifier.is_loaded and self._vision_model_worker is None:
            self._vision_model_worker = VisionModelLoadWorker(self.vision_classifier, self.ui_queue)
            self._vision_model_worker.start()

        if self._prediction_worker is None or not self._prediction_worker.is_alive():
            self._stop_event.clear()
            self._prediction_worker = PredictionWorker(
                observation_queue=self.observation_queue,
                classifier=self.classifier,
                history_store=self.history_store,
                ui_queue=self.ui_queue,
                stop_event=self._stop_event,
            )
            self._prediction_worker.start()

    def set_consent(self, granted: bool) -> None:
        if granted:
            self.consent_manager.grant_consent()
        else:
            self.consent_manager.revoke_consent()

    def set_camera_permission(self, granted: bool) -> None:
        self.webcam.set_permission(granted)

    def start_monitoring(self, start_text: bool = True, start_camera: bool = False) -> str:
        """Start a monitoring session in 'both', 'text_only', or 'face_only' mode."""
        if not start_text and not start_camera:
            raise ValueError("At least one monitoring source (text or camera) must be enabled.")

        self.start_background_services(load_vision=start_camera)
        session_id = self.session_manager.start_session()

        if start_text and start_camera:
            self.monitoring_mode = "both"
        elif start_text:
            self.monitoring_mode = "text_only"
        else:
            self.monitoring_mode = "face_only"

        if start_text:
            self.keyboard_monitor.start()
        else:
            self.keyboard_monitor.stop()

        if start_camera:
            try:
                self.start_camera()
            except Exception as exc:
                self.ui_queue.put(WorkerEvent("vision_error", str(exc)))
        else:
            self.stop_camera()

        if self._minute_log_worker is None or not self._minute_log_worker.is_alive():
            self._minute_log_stop_event.clear()
            self._minute_log_worker = MinuteLogWorker(
                log_path=self.settings.emotion_log_path,
                summary_provider=self.build_minute_log_entry,
                ui_queue=self.ui_queue,
                stop_event=self._minute_log_stop_event,
                is_paused_provider=lambda: self.session_manager.status == SourceStatus.PAUSED,
                interval_seconds=self.settings.emotion_log_interval_seconds,
            )
            self._minute_log_worker.start()

        self.audio_controller.start()
        return session_id

    def clear_face_signal(self) -> FusedSignal:
        """Clear stale face prediction when no face is detected/blurry so fusion uses text only."""
        self.fusion_engine.clear_source("face")
        session_id = self.session_manager.session_id or "standalone"
        fused = self.fusion_engine.fuse(session_id=session_id)
        self.latest_fused = fused
        return fused

    def switch_monitoring_mode(self, *, start_text: bool, start_camera: bool) -> str:
        """Start monitoring or switch live between 'both', 'face_only', and 'text_only' modes."""
        if not start_text and not start_camera:
            raise ValueError("At least one monitoring source (text or camera) must be enabled.")

        if self.session_manager.status not in (SourceStatus.ACTIVE, SourceStatus.PAUSED):
            return self.start_monitoring(start_text=start_text, start_camera=start_camera)

        if start_text and start_camera:
            self.monitoring_mode = "both"
        elif start_text:
            self.monitoring_mode = "text_only"
        else:
            self.monitoring_mode = "face_only"

        if start_text:
            self.keyboard_monitor.start()
        else:
            self.keyboard_monitor.stop()
            self.fusion_engine.clear_source("text")

        if start_camera:
            if not self.webcam.is_running:
                try:
                    self.start_camera()
                except Exception as exc:
                    self.ui_queue.put(WorkerEvent("vision_error", str(exc)))
        else:
            self.stop_camera()
            self.fusion_engine.clear_source("face")

        session_id = self.session_manager.session_id or "standalone"
        self.latest_fused = self.fusion_engine.fuse(session_id=session_id)
        return session_id

    def pause_monitoring(self) -> None:
        self.session_manager.pause_session()
        self.audio_controller.pause()

    def resume_monitoring(self) -> None:
        self.session_manager.resume_session()
        self.audio_controller.resume()

    def stop_monitoring(self) -> None:
        self.monitoring_mode = "idle"
        self.audio_controller.stop()
        self.keyboard_monitor.stop()
        self._minute_log_stop_event.set()
        if self._minute_log_worker and self._minute_log_worker.is_alive():
            self._minute_log_worker.join(timeout=2.0)
        self._minute_log_worker = None
        self.stop_camera()
        self.session_manager.stop_session()

    def build_minute_log_entry(self) -> str:
        """Build a 1-minute cumulative emotion log line combining text and camera models."""
        session_id = self.session_manager.session_id or "standalone"
        fused = self.fusion_engine.fuse(session_id=session_id)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        score_val = round(self.negative_score_engine.current_score, 2)

        if fused.status != "ok":
            return (
                f"[{ts}] Session: {session_id} | Cumulative Emotion: NO SIGNAL "
                f"| Sources: none | Negative Score: {score_val:.2f}/100"
            )

        sources_str = "+".join(
            "camera" if s == "face" else s for s in fused.available_sources
        )
        parts = []
        for src in ("text", "face"):
            contrib = fused.source_contributions.get(src)
            if contrib:
                label = "Camera" if src == "face" else "Text"
                parts.append(f"{label}: {contrib['emotion']} ({float(contrib['confidence']) * 100:.1f}%)")
        detail = " | ".join(parts) if parts else "No source details"
        return (
            f"[{ts}] Session: {session_id} | Cumulative Emotion: {fused.emotion.upper()} "
            f"({fused.confidence * 100:.1f}%, {fused.valence}) | Sources: {sources_str} "
            f"| {detail} | Negative Score: {score_val:.2f}/100"
        )

    def start_camera(self) -> None:
        """Start webcam capture and the background VisionWorker."""
        if self.session_manager.status not in (SourceStatus.ACTIVE, SourceStatus.PAUSED):
            raise RuntimeError("Start a monitoring session before enabling the webcam.")
        self.start_background_services(load_vision=True)
        self.webcam.start()

        if self._vision_worker is None or not self._vision_worker.is_alive():
            self._vision_stop_event.clear()
            self._vision_worker = VisionWorker(
                camera=self.webcam,
                classifier=self.vision_classifier,
                history_store=self.history_store,
                ui_queue=self.ui_queue,
                stop_event=self._vision_stop_event,
                session_id_provider=lambda: self.session_manager.session_id,
                is_paused_provider=lambda: self.session_manager.status == SourceStatus.PAUSED,
                sample_interval_seconds=self.settings.camera_sample_interval_seconds,
            )
            self._vision_worker.start()

    def stop_camera(self) -> None:
        """Stop VisionWorker and release the webcam cleanly."""
        self._vision_stop_event.set()
        if self._vision_worker and self._vision_worker.is_alive():
            self._vision_worker.join(timeout=2.0)
        self._vision_worker = None
        self.webcam.stop()

    def submit_text(self, text: str) -> tuple[bool, str]:
        """Submit user text to the permitted input source."""
        accepted, message, _ = self.input_source.submit_text(text)
        if accepted:
            self.session_manager.record_observation()
        return accepted, message

    def process_prediction_through_pipeline(
        self, prediction: EmotionPrediction
    ) -> tuple[FusedSignal, NegativeScoreUpdate, WateringInstruction]:
        """Run Fusion -> Negative Score -> Watering Calculation and persist results."""
        session_id = prediction.session_id or self.session_manager.session_id or "standalone"
        self.fusion_engine.ingest_prediction(prediction)
        fused = self.fusion_engine.fuse(reference_time=prediction.timestamp, session_id=session_id)
        score_update = self.negative_score_engine.update(fused)
        watering = self.watering_engine.calculate(
            negative_score=score_update.current_score,
            session_id=session_id,
        )

        self.latest_fused = fused
        self.latest_score_update = score_update
        self.latest_watering = watering
        self.audio_controller.record_fused_signal(fused)

        self.repository.save_fused_signal(fused)
        self.repository.save_negative_score(score_update)
        self.repository.save_watering_calculation(watering)
        return fused, score_update, watering

    def apply_runtime_settings(
        self,
        *,
        planned_ml: float,
        score_threshold: float,
        base_reduction_pct: float,
        max_reduction_pct: float,
        min_safe_ml: float,
        max_safe_ml: float,
        pump_flow_rate: float | None,
        text_weight: float,
        face_weight: float,
        camera_index: int,
        sample_interval: float,
    ) -> None:
        """Validate and apply updated user settings at runtime."""
        w_cfg = WateringConfig(
            plant_name=self.settings.plant_name,
            planned_quantity_ml=planned_ml,
            score_threshold=score_threshold,
            base_reduction_percent=base_reduction_pct,
            max_reduction_percent=max_reduction_pct,
            min_safe_quantity_ml=min_safe_ml,
            max_safe_quantity_ml=max_safe_ml,
            pump_flow_rate_ml_per_sec=pump_flow_rate,
            max_pump_duration_seconds=self.settings.max_pump_duration_seconds,
            simulation=True,
        )
        self.watering_engine.update_config(w_cfg)
        self.fusion_engine.config = FusionConfig(
            text_weight=text_weight,
            face_weight=face_weight,
            min_confidence=self.settings.fusion_min_confidence,
            time_window_seconds=self.settings.fusion_time_window_seconds,
        )
        self.webcam.camera_index = int(camera_index)
        if self._vision_worker is not None:
            self._vision_worker.sample_interval_seconds = max(0.5, float(sample_interval))

        self.latest_watering = self.watering_engine.calculate(
            negative_score=self.negative_score_engine.current_score,
            session_id=self.session_manager.session_id or "standalone",
        )

    def update_audio_preferences(self, *, enabled: bool, volume: int) -> None:
        """Update audio feedback preferences and persist them in SQLite app_settings."""
        clamped_vol = max(0, min(100, int(volume)))
        self.audio_controller.set_preferences(enabled=bool(enabled), volume=clamped_vol)
        self.repository.save_setting(
            "audio_preferences",
            {"enabled": bool(enabled), "volume": clamped_vol},
        )

    def get_plant_state(self, username: str = "default") -> dict[str, Any]:
        return self.growth_engine.get_plant_snapshot(username=username)

    def get_plant_history(self, username: str = "default") -> dict[str, Any]:
        return self.repository.get_plant_history(username=username, limit=60)

    def water_plant(self, username: str = "default", amount: float | None = None) -> dict[str, Any]:
        return self.growth_engine.water_manually(username=username, amount=amount)

    def sync_plant_growth(
        self,
        username: str = "default",
        *,
        event_type: str | None = None,
        description: str | None = None,
        event_key: str | None = None,
    ) -> dict[str, Any]:
        if event_type and description:
            self.growth_engine.record_meaningful_event(
                username=username,
                event_type=event_type,
                description=description,
                event_key=event_key,
            )
        return self.growth_engine.sync_growth_from_data(username=username)

    def get_recent_predictions(self, limit: int | None = None) -> list[EmotionPrediction]:
        return self.history_store.get_recent_predictions(
            limit=limit or self.settings.recent_history_limit
        )

    def clear_history(self) -> dict[str, int]:
        res = self.history_store.clear_all_history()
        pipe = self.repository.clear_all_pipeline_history()
        self.fusion_engine.reset()
        self.negative_score_engine.reset()
        self.latest_fused = None
        self.latest_score_update = None
        self.latest_watering = self.watering_engine.calculate(0.0)
        return {**res, **pipe}

    def get_status_snapshot(self) -> dict[str, str | int | bool | float | None]:
        started = (
            self.session_manager.started_at.strftime("%Y-%m-%d %H:%M:%S UTC")
            if self.session_manager.started_at
            else "—"
        )
        return {
            "session_status": self.session_manager.status.value,
            "source_name": self.input_source.source_name,
            "consent_granted": self.consent_manager.is_granted,
            "camera_running": self.webcam.is_running,
            "keyboard_running": self.keyboard_monitor.is_running,
            "monitoring_mode": self.monitoring_mode,
            "session_id": self.session_manager.session_id or "—",
            "started_at": started,
            "duration_seconds": self.session_manager.get_session_duration_seconds(),
            "total_observations": self.session_manager.total_observations,
            "total_predictions": self.session_manager.total_predictions,
            "stored_predictions": self.history_store.count_predictions(),
            "model_loaded": self.classifier.is_loaded,
            "vision_model_loaded": self.vision_classifier.is_loaded,
            "negative_score": round(self.negative_score_engine.current_score, 2),
        }

    def shutdown(self) -> None:
        """Cleanly stop camera, keylogger, audio, active sessions, and background worker threads."""
        self.audio_controller.stop()
        self.keyboard_monitor.stop()
        self._minute_log_stop_event.set()
        if self._minute_log_worker and self._minute_log_worker.is_alive():
            self._minute_log_worker.join(timeout=2.0)
        self.stop_camera()
        if self.session_manager.status in (SourceStatus.ACTIVE, SourceStatus.PAUSED):
            self.session_manager.stop_session()
        self._stop_event.set()
        if self._prediction_worker and self._prediction_worker.is_alive():
            self._prediction_worker.join(timeout=2.0)
        if self._model_worker and self._model_worker.is_alive():
            self._model_worker.join(timeout=2.0)
        if self._vision_model_worker and self._vision_model_worker.is_alive():
            self._vision_model_worker.join(timeout=2.0)
