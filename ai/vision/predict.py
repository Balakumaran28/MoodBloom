"""Facial-expression classification pipeline using face detection + local Milestone 03 MobileNetV2."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ai.vision.face_detector import FaceBox, FaceDetector
from ai.vision.preprocess import FacePreprocessor
from config.settings import DEFAULT_SETTINGS
from core.prediction import EmotionPrediction


@dataclass(frozen=True)
class FaceAnalysisResult:
    """Structured result of analyzing a single webcam frame."""

    status: str  # "ok", "no_face", "invalid_frame"
    prediction: EmotionPrediction | None = None
    face_box: FaceBox | None = None
    faces_detected: int = 0
    message: str = ""


class FacialExpressionClassifier:
    """Detects the primary face in a frame and classifies expression with local Milestone 03 MobileNetV2."""

    def __init__(
        self,
        artifact_dir: Path | str = DEFAULT_SETTINGS.vision_model_dir,
        model_name: str = DEFAULT_SETTINGS.vision_model_name,
        device: str = DEFAULT_SETTINGS.device,
        detector: FaceDetector | None = None,
        preprocessor: FacePreprocessor | None = None,
        model: Any = None,
        config: dict[str, Any] | None = None,
        id2label: dict[str, str] | None = None,
    ) -> None:
        from ai.vision.keras_predictor import KerasFacialExpressionClassifier

        self._delegate = KerasFacialExpressionClassifier(
            artifact_dir=artifact_dir,
            detector=detector,
            preprocessor=preprocessor,
            model=model,
            config=config,
            id2label=id2label,
            model_name=model_name,
        )
        self.device = device

    @property
    def model_name(self) -> str:
        return self._delegate.model_name

    @property
    def is_loaded(self) -> bool:
        return self._delegate.is_loaded

    def load_model(self) -> None:
        self._delegate.load_model()

    def predict_frame(
        self,
        frame_bgr: np.ndarray,
        session_id: str = "standalone",
        source: str = "face",
        timestamp: str | None = None,
    ) -> FaceAnalysisResult:
        return self._delegate.predict_frame(
            frame_bgr=frame_bgr,
            session_id=session_id,
            source=source,
            timestamp=timestamp,
        )
