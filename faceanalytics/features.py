"""Explainable, hand-crafted face descriptors.

These features are deliberately classical: local binary patterns and a
gradient histogram. They are weaker than learned embeddings, but every value
can be inspected, which is the point of this repository.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def normalize_patch(image: np.ndarray, size: tuple[int, int] = (64, 64)) -> np.ndarray:
    gray = to_gray(image)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def lbp_histogram(image: np.ndarray, grid: tuple[int, int] = (4, 4), bins: int = 256) -> np.ndarray:
    """Local binary pattern histogram over a spatial grid."""
    gray = normalize_patch(image)
    rows, cols = np.indices(gray.shape)
    encoded = np.zeros_like(gray, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))):
        neighbour = np.roll(np.roll(gray, dy, axis=0), dx, axis=1)
        encoded |= ((neighbour >= gray).astype(np.uint8) << bit)
    hist = []
    gy, gx = np.array_split(encoded, grid[0], axis=0), None
    for row in gy:
        for cell in np.array_split(row, grid[1], axis=1):
            counts, _ = np.histogram(cell.ravel(), bins=bins, range=(0, bins))
            hist.extend(counts)
    return np.asarray(hist, dtype=np.float32)


def hog_descriptor(image: np.ndarray) -> np.ndarray:
    """Gradient orientation histogram of a normalized face patch."""
    gray = normalize_patch(image)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = 9
    cells = 4
    cell_h, cell_w = magnitude.shape[0] // cells, magnitude.shape[1] // cells
    parts = []
    for r in range(cells):
        for c in range(cells):
            mag = magnitude[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            ang = angle[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] % 180
            hist, _ = np.histogram(ang.ravel(), bins=bins, range=(0, 180), weights=mag.ravel())
            parts.append(hist)
    vector = np.concatenate(parts).astype(np.float32)
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def describe(image: np.ndarray) -> np.ndarray:
    """Concatenated, L2-normalized description of a face patch."""
    vector = np.concatenate([lbp_histogram(image), hog_descriptor(image)])
    vector = np.nan_to_num(vector)
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector
