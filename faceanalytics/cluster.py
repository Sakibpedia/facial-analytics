"""Unsupervised grouping of face descriptions."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from .verify import batch_embeddings


def cluster_faces(images: list[np.ndarray], k: int, seed: int = 0, crop: bool = True) -> np.ndarray:
    if len(images) < k:
        raise ValueError("k cannot exceed the number of images")
    matrix = batch_embeddings(images, crop=crop)
    model = KMeans(n_clusters=k, random_state=seed, n_init=10)
    return model.fit_predict(matrix)


def similarity_matrix(images: list[np.ndarray], crop: bool = True) -> np.ndarray:
    matrix = batch_embeddings(images, crop=crop)
    return matrix @ matrix.T
