"""Analytical face recognition with explainable classical features."""

from .detect import FaceBox, anonymize, detect_faces
from .features import describe, hog_descriptor, lbp_histogram
from .verify import VerificationResult, cosine, embedding, verify

__all__ = [
    "FaceBox",
    "VerificationResult",
    "anonymize",
    "cosine",
    "describe",
    "detect_faces",
    "embedding",
    "hog_descriptor",
    "lbp_histogram",
    "verify",
]
