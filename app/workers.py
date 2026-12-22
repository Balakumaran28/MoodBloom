"""Background worker threads for non-blocking NLP, Vision, and logging operations."""

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

from ai.predict import EmotionClassifier
from ai.vision.camera import CameraError, WebcamCapture
from ai.vision.predict import FacialExpressionClassifier
from core.observation import TextObservation
from storage.history import HistoryStore


@dataclass(frozen=True)
class WorkerEvent:
    """Thread-safe message sent from background workers to the UI thread."""

    event_type: str
    payload: Any = None


class ModelLoadWorker(threading.Thread):
    """Loads the local Milestone 01 NLP emotion model in a background thread."""

    def __init__(
        self,
        classifier: EmotionClassifier,
        ui_queue: queue.Queue[WorkerEvent],
    ) -> None:
        super().__init__(name="MoodBloom-NLPLoader", daemon=True)
        self.classifier = classifier
        self.ui_queue = ui_queue

    def run(self) -> None:
        try:
            self.classifier.load_model()
            self.ui_queue.put(WorkerEvent("model_ready", self.classifier.model_name))
        except Exception as exc:
            self.ui_queue.put(WorkerEvent("model_error", str(exc)))


class VisionModelLoadWorker(threading.Thread):
    """Loads the local Milestone 03 MobileNetV2 facial-expression model in a background thread."""

    def __init__(
        self,
        classifier: FacialExpressionClassifier,
        ui_queue: queue.Queue[WorkerEvent],
    ) -> None:
        super().__init__(name="MoodBloom-VisionLoader", daemon=True)
        self.classifier = classifier
        self.ui_queue = ui_queue

    def run(self) -> None:
        try:
            self.classifier.load_model()
            self.ui_queue.put(WorkerEvent("vision_model_ready", self.classifier.model_name))
        except Exception as exc:
            self.ui_queue.put(WorkerEvent("vision_model_error", str(exc)))


class PredictionWorker(threading.Thread):
    """Consumes TextObservations from the monitoring queue and runs local NLP inference."""

    def __init__(
        self,
        observation_queue: queue.Queue[TextObservation],
        classifier: EmotionClassifier,
        history_store: HistoryStore,
        ui_queue: queue.Queue[WorkerEvent],
        stop_event: threading.Event,
    ) -> None:
        super().__init__(name="MoodBloom-NLPPredictor", daemon=True)
        self.observation_queue = observation_queue
        self.classifier = classifier
        self.history_store = history_store
        self.ui_queue = ui_queue
        self.stop_event = stop_event

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                observation = self.observation_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                prediction = self.classifier.predict_observation(observation)
                self.history_store.save_prediction(prediction)
                self.ui_queue.put(WorkerEvent("prediction_ready", prediction))
            except Exception as exc:
                self.ui_queue.put(WorkerEvent("prediction_error", str(exc)))
            finally:
                self.observation_queue.task_done()


class VisionWorker(threading.Thread):
    """Periodically samples webcam frames, runs facial-expression inference, and discards frames."""

    def __init__(
        self,
        camera: WebcamCapture,
        classifier: FacialExpressionClassifier,
        history_store: HistoryStore,
        ui_queue: queue.Queue[WorkerEvent],
        stop_event: threading.Event,
        session_id_provider: Any,
        is_paused_provider: Any,
        sample_interval_seconds: float = 3.0,
    ) -> None:
        super().__init__(name="MoodBloom-VisionWorker", daemon=True)
        self.camera = camera
        self.classifier = classifier
        self.history_store = history_store
        self.ui_queue = ui_queue
        self.stop_event = stop_event
        self.session_id_provider = session_id_provider
        self.is_paused_provider = is_paused_provider
        self.sample_interval_seconds = max(0.5, float(sample_interval_seconds))

    def run(self) -> None:
        while not self.stop_event.is_set():
            if self.is_paused_provider() or not self.camera.is_running:
                time.sleep(0.25)
                continue

            try:
                if not self.classifier.is_loaded:
                    self.ui_queue.put(WorkerEvent("vision_status", "Loading vision model..."))
                frame = self.camera.read_frame()
                session_id = self.session_id_provider() or "standalone"
                result = self.classifier.predict_frame(frame, session_id=session_id, source="camera")
                # Explicitly release frame reference immediately after inference
                del frame

                if result.status == "ok" and result.prediction is not None:
                    self.history_store.save_prediction(result.prediction)
                    self.ui_queue.put(WorkerEvent("face_prediction_ready", result))
                else:
                    self.ui_queue.put(WorkerEvent("vision_status", result.message))
            except CameraError as exc:
                self.ui_queue.put(WorkerEvent("vision_error", str(exc)))
                self.camera.stop()
                break
            except Exception as exc:
                self.ui_queue.put(WorkerEvent("vision_error", str(exc)))

            # Sleep in small increments so stop_event is responsive
            slept = 0.0
            while slept < self.sample_interval_seconds and not self.stop_event.is_set():
                time.sleep(0.2)
                slept += 0.2


class MinuteLogWorker(threading.Thread):
    """Appends a cumulative (text + camera) emotion summary to a log file every 1 minute."""

    def __init__(
        self,
        log_path: Any,
        summary_provider: Any,
        ui_queue: queue.Queue[WorkerEvent],
        stop_event: threading.Event,
        is_paused_provider: Any,
        interval_seconds: float = 60.0,
    ) -> None:
        super().__init__(name="MoodBloom-MinuteLogger", daemon=True)
        self.log_path = log_path
        self.summary_provider = summary_provider
        self.ui_queue = ui_queue
        self.stop_event = stop_event
        self.is_paused_provider = is_paused_provider
        self.interval_seconds = max(5.0, float(interval_seconds))

    def run(self) -> None:
        while not self.stop_event.is_set():
            slept = 0.0
            while slept < self.interval_seconds and not self.stop_event.is_set():
                time.sleep(0.5)
                slept += 0.5

            if self.stop_event.is_set() or self.is_paused_provider():
                continue

            try:
                log_line = self.summary_provider()
                if log_line:
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.log_path, "a", encoding="utf-8") as f:
                        f.write(log_line + "\n")
                    self.ui_queue.put(WorkerEvent("minute_log_ready", log_line))
            except Exception as exc:
                self.ui_queue.put(WorkerEvent("minute_log_error", str(exc)))
