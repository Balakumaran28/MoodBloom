"""OpenCV Haar-cascade face detection for MoodBloom."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceBox:
    """Bounding box for a detected face in pixel coordinates."""

    x: int
    y: int
    w: int
    h: int

    @property
    def area(self) -> int:
        return self.w * self.h


class FaceDetector:
    """Detects human faces in BGR frames using OpenCV's built-in Haar Cascade."""

    def __init__(
        self,
        cascade_path: str | None = None,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (48, 48),
    ) -> None:
        default_cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        resolved = Path(cascade_path) if cascade_path else default_cascade
        if not resolved.exists():
            raise FileNotFoundError(f"Haar cascade file not found at: {resolved}")

        self._classifier = cv2.CascadeClassifier(str(resolved))
        if self._classifier.empty():
            raise RuntimeError(f"Failed to load Haar cascade from: {resolved}")

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect_faces(self, frame_bgr: np.ndarray) -> list[FaceBox]:
        """Return all detected faces in a BGR image frame."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            raise ValueError("Invalid or empty image frame.")
        if frame_bgr.ndim not in (2, 3):
            raise ValueError("Image frame must be 2D grayscale or 3D BGR.")

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        detections = self._classifier.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )
        if detections is None or len(detections) == 0:
            return []
        return [FaceBox(int(x), int(y), int(w), int(h)) for (x, y, w, h) in detections]

    def select_primary_face(self, faces: list[FaceBox]) -> FaceBox | None:
        """Select the largest detected face (closest/most prominent subject)."""
        if not faces:
            return None
        return max(faces, key=lambda box: box.area)
