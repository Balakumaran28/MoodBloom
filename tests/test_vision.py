"""Tests for webcam capture, face detection, preprocessing, and Milestone 03 expression classification."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ai.vision.camera import CameraError, WebcamCapture
from ai.vision.face_detector import FaceBox, FaceDetector
from ai.vision.predict import FacialExpressionClassifier
from ai.vision.preprocess import FacePreprocessor


def test_camera_requires_permission_and_handles_missing_device() -> None:
    cam = WebcamCapture(camera_index=99)
    with pytest.raises(PermissionError):
        cam.start()

    cam.set_permission(True)
    with patch("ai.vision.camera.cv2.VideoCapture") as mock_vc:
        inst = MagicMock()
        inst.isOpened.return_value = False
        mock_vc.return_value = inst
        with pytest.raises(CameraError):
            cam.start()


def test_camera_read_and_stop_with_mock() -> None:
    cam = WebcamCapture(camera_index=0)
    cam.set_permission(True)
    fake_frame = np.zeros((120, 160, 3), dtype=np.uint8)

    with patch("ai.vision.camera.cv2.VideoCapture") as mock_vc:
        inst = MagicMock()
        inst.isOpened.return_value = True
        inst.read.return_value = (True, fake_frame)
        mock_vc.return_value = inst

        cam.start()
        assert cam.is_running
        frame = cam.read_frame()
        assert frame.shape == (120, 160, 3)

        cam.stop()
        inst.release.assert_called_once()


def test_face_detector_handles_invalid_and_no_face_and_multi_face() -> None:
    detector = FaceDetector()
    with pytest.raises(ValueError):
        detector.detect_faces(np.array([]))

    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    assert detector.detect_faces(blank) == []

    boxes = [FaceBox(10, 10, 40, 40), FaceBox(50, 50, 100, 100)]
    primary = detector.select_primary_face(boxes)
    assert primary == FaceBox(50, 50, 100, 100)


def test_face_preprocessor_extracts_rgb_pil_image() -> None:
    prep = FacePreprocessor(padding_ratio=0.1)
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    img = prep.extract_face_image(frame, FaceBox(50, 50, 80, 80))
    assert img.mode == "RGB"
    assert img.size[0] >= 80 and img.size[1] >= 80


class _DummyKerasModel:
    def predict(self, x, verbose=0):
        return np.array([[0.01, 0.01, 0.02, 0.90, 0.02, 0.01, 0.03]], dtype=np.float32)


def test_facial_expression_classifier_with_mocked_detector_and_model() -> None:
    fake_detector = MagicMock(spec=FaceDetector)
    fake_detector.detect_faces.return_value = [FaceBox(20, 20, 100, 100)]
    fake_detector.select_primary_face.return_value = FaceBox(20, 20, 100, 100)

    clf = FacialExpressionClassifier(
        detector=fake_detector,
        model=_DummyKerasModel(),
        config={
            "selected_model": "mobilenetv2",
            "preprocessing_mode": "mobilenetv2_rgb_96",
            "input_size": [96, 96],
        },
        id2label={
            "0": "angry",
            "1": "disgust",
            "2": "fear",
            "3": "happy",
            "4": "sad",
            "5": "surprise",
            "6": "neutral",
        },
    )
    frame = np.zeros((200, 200, 3), dtype=np.uint8)

    res = clf.predict_frame(frame, session_id="sess_1")
    assert res.status == "ok"
    assert res.prediction is not None
    assert res.prediction.emotion == "happy"
    assert res.prediction.source == "face"
    assert 0.0 < res.prediction.confidence <= 1.0
