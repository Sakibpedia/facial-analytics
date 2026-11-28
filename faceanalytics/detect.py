"""Face detection and privacy-oriented face blurring."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceBox:
    x: int
    y: int
    w: int
    h: int

    @property
    def area(self) -> int:
        return self.w * self.h

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.y : self.y + self.h, self.x : self.x + self.w]


def _cascade():
    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2.data, "haarcascades"):
        raise RuntimeError(
            "Haar cascades are unavailable in this OpenCV build. Install "
            "opencv-python 4.x or supply boxes explicitly to anonymize()."
        )
    path = f"{cv2.data.haarcascades}haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise RuntimeError(f"Could not load Haar cascade from {path}")
    return cascade


def detect_faces(image: np.ndarray, scale_factor: float = 1.1, neighbors: int = 4) -> list[FaceBox]:
    """Return face boxes in an RGB or BGR image.

    The detector is a Haar cascade when the OpenCV build provides one. It is
    deterministic, CPU-only and easy to audit, but it is a baseline rather than
    a state-of-the-art neural detector.
    """
    if image is None or image.size == 0:
        return []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = cv2.equalizeHist(gray)
    rects = _cascade().detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=neighbors)
    return [FaceBox(int(x), int(y), int(w), int(h)) for x, y, w, h in rects]


def largest_face(image: np.ndarray) -> FaceBox | None:
    boxes = detect_faces(image)
    return max(boxes, key=lambda b: b.area) if boxes else None


def anonymize(image: np.ndarray, boxes: list[FaceBox] | None = None) -> np.ndarray:
    """Blur detected faces. Pass boxes explicitly to avoid re-detection."""
    output = image.copy()
    for box in boxes if boxes is not None else detect_faces(image):
        patch = box.crop(output)
        if patch.size == 0:
            continue
        k = max(1, min(box.w, box.h) // 8) | 1  # odd kernel
        blurred = cv2.GaussianBlur(patch, (k, k), 0)
        output[box.y : box.y + box.h, box.x : box.x + box.w] = blurred
    return output
