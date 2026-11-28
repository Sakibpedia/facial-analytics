"""Face verification with an explainable similarity score."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detect import detect_faces, largest_face
from .features import describe


@dataclass(frozen=True)
class VerificationResult:
    score: float
    threshold: float
    decision: bool

    def as_dict(self) -> dict:
        return {"score": round(self.score, 4), "threshold": self.threshold, "match": self.decision}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def embedding(image: np.ndarray, crop: bool = True) -> np.ndarray:
    """Describe either a full image's largest face or an already-cropped patch."""
    if crop:
        box = largest_face(image)
        if box is None:
            raise ValueError("no face found in image")
        image = box.crop(image)
    return describe(image)


def verify(first: np.ndarray, second: np.ndarray, threshold: float = 0.85, crop: bool = True) -> VerificationResult:
    score = cosine(embedding(first, crop), embedding(second, crop))
    return VerificationResult(score=score, threshold=threshold, decision=score >= threshold)


def batch_embeddings(images: list[np.ndarray], crop: bool = True) -> np.ndarray:
    return np.stack([embedding(img, crop=crop) for img in images])
