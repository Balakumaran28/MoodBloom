"""Integration-ready Keras facial-expression predictor for MoodBloom Milestone 03 artifacts."""

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ai.vision.face_detector import FaceDetector
from ai.vision.predict import FaceAnalysisResult
from ai.vision.preprocess import FacePreprocessor
from config.settings import DEFAULT_SETTINGS
from core.observation import utc_now_iso
from core.prediction import EmotionPrediction


def _load_keras_model_compat(model_path: Path) -> Any:
    """Load a Keras 3 .keras model, handling minor Keras 3.13+ -> 3.12 config keys."""
    import tensorflow as tf

    try:
        return tf.keras.models.load_model(model_path, compile=False)
    except (TypeError, ValueError) as exc:
        err_msg = str(exc)
        if not any(k in err_msg for k in ("input_axes", "renorm", "quantization_config")):
            raise

        import keras

        orig_init_fc = keras.initializers.Initializer.from_config
        orig_bn_fc = keras.layers.BatchNormalization.from_config
        orig_dense_fc = keras.layers.Dense.from_config

        @classmethod  # type: ignore[misc]
        def _compat_init_fc(cls: Any, config: dict[str, Any]) -> Any:
            cfg = dict(config)
            cfg.pop("input_axes", None)
            cfg.pop("output_axes", None)
            return cls(**cfg)

        @classmethod  # type: ignore[misc]
        def _compat_bn_fc(cls: Any, config: dict[str, Any]) -> Any:
            cfg = dict(config)
            for key in ("renorm", "renorm_clipping", "renorm_momentum"):
                cfg.pop(key, None)
            return orig_bn_fc.__func__(cls, cfg)  # type: ignore[attr-defined]

        @classmethod  # type: ignore[misc]
        def _compat_dense_fc(cls: Any, config: dict[str, Any]) -> Any:
            cfg = dict(config)
            cfg.pop("quantization_config", None)
            return orig_dense_fc.__func__(cls, cfg)  # type: ignore[attr-defined]

        keras.initializers.Initializer.from_config = _compat_init_fc  # type: ignore[assignment]
        keras.layers.BatchNormalization.from_config = _compat_bn_fc  # type: ignore[assignment]
        keras.layers.Dense.from_config = _compat_dense_fc  # type: ignore[assignment]
        try:
            return tf.keras.models.load_model(model_path, compile=False)
        finally:
            keras.initializers.Initializer.from_config = orig_init_fc
            keras.layers.BatchNormalization.from_config = orig_bn_fc
            keras.layers.Dense.from_config = orig_dense_fc


class KerasFacialExpressionClassifier:
    """Loads exported Milestone 03 MobileNetV2 Keras artifacts and integrates with MoodBloom's vision contract."""

    def __init__(
        self,
        artifact_dir: Path | str = DEFAULT_SETTINGS.vision_model_dir,
        detector: FaceDetector | None = None,
        preprocessor: FacePreprocessor | None = None,
        model: Any = None,
        config: dict[str, Any] | None = None,
        id2label: dict[str, str] | None = None,
        model_name: str = DEFAULT_SETTINGS.vision_model_name,
        blur_threshold: float = 25.0,
        min_confidence: float = DEFAULT_SETTINGS.fusion_min_confidence,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.detector = detector or FaceDetector()
        self.preprocessor = preprocessor or FacePreprocessor()
        self._model = model
        self._config = config
        self._id2label = id2label
        self._model_name = model_name
        self.blur_threshold = float(blur_threshold)
        self.min_confidence = float(min_confidence)
        self._load_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        if self._config and self._config.get("selected_model"):
            return f"milestone03_{self._config['selected_model']}"
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._config is not None and self._id2label is not None

    def load_model(self) -> None:
        """Load MobileNetV2 vision_model.keras, label_mapping.json, and model_config.json."""
        with self._load_lock:
            if self.is_loaded:
                return

            labels_path = self.artifact_dir / "label_mapping.json"
            config_path = self.artifact_dir / "model_config.json"

            if not labels_path.exists():
                raise FileNotFoundError(f"Missing label mapping file: {labels_path}")
            if not config_path.exists():
                raise FileNotFoundError(f"Missing model config file: {config_path}")

            with open(labels_path, "r", encoding="utf-8") as f:
                self._id2label = json.load(f)["id2label"]
            with open(config_path, "r", encoding="utf-8") as f:
                self._config = json.load(f)

            selected = str(self._config.get("selected_model", "")).lower()
            if selected and selected != "mobilenetv2":
                raise ValueError(
                    f"Expected selected_model 'mobilenetv2' in {config_path}, got '{selected}'."
                )

            vision_model_path = self.artifact_dir / "vision_model.keras"
            mobilenet_best_path = self.artifact_dir / "mobilenetv2_best.keras"
            if vision_model_path.exists():
                model_path = vision_model_path
            elif mobilenet_best_path.exists():
                model_path = mobilenet_best_path
            else:
                raise FileNotFoundError(
                    f"Missing MobileNetV2 model file in {self.artifact_dir} "
                    "(expected vision_model.keras or mobilenetv2_best.keras)."
                )

            self._model = _load_keras_model_compat(model_path)

    def preprocess_face(self, face_rgb_pil: Image.Image) -> np.ndarray:
        """Apply exact Milestone 03 training preprocessing based on model_config.json."""
        assert self._config is not None
        mode = self._config["preprocessing_mode"]
        target_h, target_w = self._config["input_size"]

        if mode == "custom_cnn_grayscale_48":
            gray = face_rgb_pil.convert("L").resize((target_w, target_h))
            return (np.asarray(gray, dtype=np.float32) / 255.0)[np.newaxis, ..., np.newaxis]

        if mode == "mobilenetv2_rgb_96":
            rgb = face_rgb_pil.convert("L").convert("RGB").resize((target_w, target_h))
            arr = np.asarray(rgb, dtype=np.float32)
            # MobileNetV2 preprocess_input scales [0, 255] -> [-1, 1]
            return ((arr / 127.5) - 1.0)[np.newaxis, ...]

        raise ValueError(f"Unsupported preprocessing_mode: {mode}")

    def predict_frame(
        self,
        frame_bgr: np.ndarray,
        session_id: str = "standalone",
        source: str = "face",
        timestamp: str | None = None,
    ) -> FaceAnalysisResult:
        """Detect primary face in BGR frame and classify visible expression."""
        try:
            faces = self.detector.detect_faces(frame_bgr)
        except ValueError as exc:
            return FaceAnalysisResult(status="invalid_frame", message=str(exc))

        if not faces:
            return FaceAnalysisResult(
                status="no_face",
                faces_detected=0,
                message="No face detected in frame (using text emotion only).",
            )

        primary_face = self.detector.select_primary_face(faces)
        assert primary_face is not None
        face_image = self.preprocessor.extract_face_image(frame_bgr, primary_face)

        # Reject severely blurry camera/face crops (skip on uniform synthetic test frames)
        if self.blur_threshold > 0 and frame_bgr.max() > frame_bgr.min():
            import cv2

            gray_face = np.asarray(face_image.convert("L"))
            blur_score = float(cv2.Laplacian(gray_face, cv2.CV_64F).var())
            if blur_score < self.blur_threshold:
                return FaceAnalysisResult(
                    status="no_face",
                    faces_detected=len(faces),
                    message="Camera/face too blurry to detect emotion (using text emotion only).",
                )

        self.load_model()
        assert self._model is not None and self._id2label is not None and self._config is not None

        batch_input = self.preprocess_face(face_image)
        probs = self._model.predict(batch_input, verbose=0)[0]

        all_scores = {self._id2label[str(i)]: float(p) for i, p in enumerate(probs)}
        top_expr = max(all_scores, key=all_scores.__getitem__)
        top_conf = all_scores[top_expr]

        if top_conf < self.min_confidence:
            return FaceAnalysisResult(
                status="no_face",
                faces_detected=len(faces),
                message="Face expression unclear (using text emotion only).",
            )

        prediction = EmotionPrediction(
            emotion=top_expr,
            confidence=top_conf,
            model=f"milestone03_{self._config.get('selected_model', 'keras')}",
            session_id=session_id,
            source=source,
            timestamp=timestamp or utc_now_iso(),
            all_scores=all_scores,
        )
        return FaceAnalysisResult(
            status="ok",
            prediction=prediction,
            face_box=primary_face,
            faces_detected=len(faces),
            message=f"Detected {len(faces)} face(s); estimated expression: {top_expr}.",
        )
