import numpy as np

from faceanalytics.cluster import cluster_faces, similarity_matrix
from faceanalytics.detect import FaceBox, anonymize
from faceanalytics.features import describe, hog_descriptor, lbp_histogram
from faceanalytics.verify import cosine, verify


def patch(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (80, 80, 3), dtype=np.uint8)


def test_descriptors_are_normalized_and_stable():
    d = describe(patch(1))
    assert d.shape == (4 * 4 * 256 + 4 * 4 * 9,)
    assert np.isclose(np.linalg.norm(d), 1.0)
    assert np.array_equal(d, describe(patch(1)))


def test_lbp_and_hog_have_fixed_shapes():
    assert lbp_histogram(patch(2)).shape == (4096,)
    assert hog_descriptor(patch(2)).shape == (144,)


def test_cosine_identity_and_orthogonality():
    a = np.array([1.0, 2.0, 3.0])
    assert np.isclose(cosine(a, a), 1.0)
    assert np.isclose(cosine(a, np.array([0.0, 0.0, 0.0])), 0.0)


def test_verify_without_detection():
    first = patch(5)
    same = verify(first, first.copy(), threshold=0.9, crop=False)
    other = verify(first, patch(9), threshold=0.9, crop=False)
    assert same.decision and np.isclose(same.score, 1.0)
    assert 0.0 <= other.score <= 1.0


def test_clustering_and_similarity():
    images = [patch(1), patch(1), patch(20), patch(20)]
    labels = cluster_faces(images, k=2, crop=False)
    assert len(set(labels.tolist())) == 2
    assert labels[0] == labels[1]
    matrix = similarity_matrix(images, crop=False)
    assert matrix.shape == (4, 4)
    assert np.allclose(matrix, matrix.T)


def test_anonymize_with_explicit_boxes():
    image = patch(3)
    box = FaceBox(10, 10, 30, 30)
    out = anonymize(image, [box])
    assert out.shape == image.shape
    assert not np.array_equal(out[10:40, 10:40], image[10:40, 10:40])
    assert np.array_equal(out[:10], image[:10])
