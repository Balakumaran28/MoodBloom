"""Webcam discovery and frame capture using OpenCV."""

import threading
from typing import Any

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when the webcam cannot be accessed or fails during capture."""


class WebcamCapture:
    """Thread-safe, permission-gated OpenCV webcam wrapper."""

    def __init__(self, camera_index: int = 0) -> None:
        self.camera_index = camera_index
        self._cap: Any = None
        self._lock = threading.Lock()
        self._permission_granted = False

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._cap is not None and bool(self._cap.isOpened())

    def set_permission(self, granted: bool) -> None:
        self._permission_granted = bool(granted)

    @staticmethod
    def list_available_cameras(max_index: int = 3) -> list[int]:
        """Probe camera indices 0..max_index-1 and return indices that open cleanly."""
        available: list[int] = []
        for idx in range(max_index):
            cap = cv2.VideoCapture(idx)
            try:
                if cap is not None and cap.isOpened():
                    available.append(idx)
            finally:
                if cap is not None:
                    cap.release()
        return available

    def start(self) -> None:
        """Open the configured webcam after verifying explicit camera permission."""
        if not self._permission_granted:
            raise PermissionError("Explicit camera permission is required before starting the webcam.")

        with self._lock:
            if self._cap is not None and self._cap.isOpened():
                return
            cap = cv2.VideoCapture(self.camera_index)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                raise CameraError(
                    f"Unable to open camera index {self.camera_index}. "
                    "No camera detected, permission denied by OS, or camera is already in use."
                )
            self._cap = cap

    def read_frame(self) -> np.ndarray:
        """Capture and return a single BGR frame from the webcam."""
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                raise CameraError("Camera is not active.")
            ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0:
            raise CameraError("Failed to read a valid frame from the camera (possible disconnection).")
        return frame

    def stop(self) -> None:
        """Release the webcam resource cleanly."""
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                finally:
                    self._cap = None
