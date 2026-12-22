"""Tests for Milestone 03 KerasFacialExpressionClassifier integration."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from ai.vision.face_detector import FaceBox, FaceDetector
from ai.vision.keras_predictor import KerasFacialExpressionClassifier


class _MockKerasModel:
    def predict(self, x, verbose=0):
        # 7-class probabilities peaking at index 3 ('happy')
        return np.array([[0.01, 0.01, 0.02, 0.90, 0.02, 0.01, 0.03]], dtype=np.float32)


def test_keras_predictor_preprocessing_and_output_contract(tmp_path: Path) -> None:
    fake_detector = MagicMock(spec=FaceDetector)
    fake_detector.detect_faces.return_value = [FaceBox(10, 10, 60, 60)]
    fake_detector.select_primary_face.return_value = FaceBox(10, 10, 60, 60)

    id2label = {
        "0": "angry",
        "1": "disgust",
        "2": "fear",
        "3": "happy",
        "4": "sad",
        "5": "surprise",
        "6": "neutral",
    }

    # Test Custom CNN grayscale 48x48 mode
    clf_cnn = KerasFacialExpressionClassifier(
        artifact_dir=tmp_path,
        detector=fake_detector,
        model=_MockKerasModel(),
        config={"selected_model": "custom_cnn", "preprocessing_mode": "custom_cnn_grayscale_48", "input_size": [48, 48]},
        id2label=id2label,
    )
    arr_cnn = clf_cnn.preprocess_face(Image.new("RGB", (80, 80), color=(128, 128, 128)))
    assert arr_cnn.shape == (1, 48, 48, 1)
    assert 0.0 <= arr_cnn.min() <= arr_cnn.max() <= 1.0

    # Test MobileNetV2 RGB 96x96 mode
    clf_tl = KerasFacialExpressionClassifier(
        artifact_dir=tmp_path,
        detector=fake_detector,
        model=_MockKerasModel(),
        config={"selected_model": "mobilenetv2", "preprocessing_mode": "mobilenetv2_rgb_96", "input_size": [96, 96]},
        id2label=id2label,
    )
    arr_tl = clf_tl.preprocess_face(Image.new("RGB", (80, 80), color=(255, 255, 255)))
    assert arr_tl.shape == (1, 96, 96, 3)
    assert np.isclose(arr_tl.max(), 1.0, atol=1e-4)

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    res = clf_tl.predict_frame(frame, session_id="sess_m3")
    assert res.status == "ok"
    assert res.prediction is not None
    assert res.prediction.emotion == "happy"
    assert res.prediction.source == "face"
    assert len(res.prediction.all_scores) == 7


def test_keras_predictor_handles_no_face_and_invalid_frame(tmp_path: Path) -> None:
    clf = KerasFacialExpressionClassifier(
        artifact_dir=tmp_path,
        model=_MockKerasModel(),
        config={"selected_model": "custom_cnn", "preprocessing_mode": "custom_cnn_grayscale_48", "input_size": [48, 48]},
        id2label={"0": "angry", "1": "disgust", "2": "fear", "3": "happy", "4": "sad", "5": "surprise", "6": "neutral"},
    )
    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    no_face_res = clf.predict_frame(blank)
    assert no_face_res.status == "no_face"
    assert no_face_res.prediction is None

    invalid_res = clf.predict_frame(np.array([]))
    assert invalid_res.status == "invalid_frame"
