"""End-to-end integration tests for MoodBloomController (NLP + Fusion + Score + Watering + Audio)."""

import queue
import time
from pathlib import Path

from app.interface import MoodBloomController
from config.settings import AppSettings
from core.prediction import EmotionPrediction


def test_end_to_end_monitoring_and_prediction_pipeline(tmp_path: Path) -> None:
    settings = AppSettings(db_path=tmp_path / "integration.db")
    controller = MoodBloomController(settings=settings)
    controller.audio_service._play_wav_fn = lambda _b: None
    controller.audio_service._purge_fn = lambda: None

    try:
        controller.set_consent(True)
        session_id = controller.start_monitoring()
        assert session_id.startswith("sess_")

        accepted, _ = controller.submit_text("I am thrilled and grateful for how well this works!")
        assert accepted

        deadline = time.time() + 120.0
        prediction_event = None
        while time.time() < deadline:
            try:
                event = controller.ui_queue.get(timeout=0.5)
                if event.event_type == "prediction_ready":
                    prediction_event = event
                    break
                if event.event_type in ("model_error", "prediction_error"):
                    raise AssertionError(f"Worker failed: {event.payload}")
            except queue.Empty:
                continue

        assert prediction_event is not None, "Timed out waiting for prediction_ready event."
        pred = prediction_event.payload
        assert pred.session_id == session_id

        # Run downstream pipeline (Fusion -> Score -> Watering -> Audio)
        fused, score_upd, watering = controller.process_prediction_through_pipeline(pred)
        assert fused.status == "ok"
        assert 0.0 <= score_upd.current_score <= 100.0
        assert watering.adjusted_quantity_ml <= watering.planned_quantity_ml

        # Inject a simulated facial prediction (camera-free test of two-source fusion)
        face_pred = EmotionPrediction(
            emotion="sad",
            confidence=0.85,
            model="test-vision",
            session_id=session_id,
            source="face",
            all_scores={"sad": 0.85, "neutral": 0.15},
        )
        fused2, score2, watering2 = controller.process_prediction_through_pipeline(face_pred)
        assert "face" in fused2.available_sources
        assert score2.current_score >= 0.0
        assert watering2.adjusted_quantity_ml <= watering2.planned_quantity_ml

        controller.stop_monitoring()
        cleared = controller.clear_history()
        assert cleared["predictions_deleted"] >= 1
    finally:
        controller.shutdown()
