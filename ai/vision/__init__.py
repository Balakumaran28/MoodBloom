"""Computer vision package for MoodBloom facial-expression recognition."""

from ai.vision.camera import CameraError, WebcamCapture
from ai.vision.face_detector import FaceBox, FaceDetector
from ai.vision.model_loader import VisionModelBundle, VisionModelLoader
from ai.vision.predict import FaceAnalysisResult, FacialExpressionClassifier
from ai.vision.preprocess import FacePreprocessor

__all__ = [
    "CameraError",
    "FaceAnalysisResult",
    "FaceBox",
    "FaceDetector",
    "FacePreprocessor",
    "FacialExpressionClassifier",
    "VisionModelBundle",
    "VisionModelLoader",
    "WebcamCapture",
]
