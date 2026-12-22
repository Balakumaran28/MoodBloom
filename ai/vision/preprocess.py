"""Face-region extraction and image preprocessing for ViT expression classification."""

import cv2
import numpy as np
from PIL import Image

from ai.vision.face_detector import FaceBox


class FacePreprocessor:
    """Extracts a padded face crop and converts it to an RGB PIL Image."""

    def __init__(self, padding_ratio: float = 0.12) -> None:
        self.padding_ratio = padding_ratio

    def extract_face_image(self, frame_bgr: np.ndarray, box: FaceBox) -> Image.Image:
        """Crop the face bounding box (with margin) and return an RGB PIL Image."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            raise ValueError("Invalid or empty image frame.")

        height, width = frame_bgr.shape[:2]
        pad_w = int(box.w * self.padding_ratio)
        pad_h = int(box.h * self.padding_ratio)

        x1 = max(0, box.x - pad_w)
        y1 = max(0, box.y - pad_h)
        x2 = min(width, box.x + box.w + pad_w)
        y2 = min(height, box.y + box.h + pad_h)

        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            raise ValueError("Extracted face crop is empty.")

        if crop.ndim == 2:
            rgb = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
