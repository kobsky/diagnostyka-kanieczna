"""Testy adaptive_segment / segment_batch."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label

from ust_toolbox.postprocessing.segmentation import adaptive_segment, segment_batch


def _gauss_blob(grid: int, cy: int, cx: int, sigma: float, amp: float = 1.0) -> np.ndarray:
    yy, xx = np.mgrid[0:grid, 0:grid]
    return amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))


def test_adaptive_segment_empty_input() -> None:
    m = adaptive_segment(np.zeros((64, 64)))
    assert m.sum() == 0


def test_adaptive_segment_single_blob() -> None:
    img = _gauss_blob(64, 32, 32, sigma=3.0)
    img /= img.max()
    m = adaptive_segment(img, min_component_size=10, max_component_size=200)
    assert m[32, 32] == 1
    size = int(m.sum())
    assert 10 <= size <= 200


def test_adaptive_segment_two_separate_blobs() -> None:
    img = _gauss_blob(64, 20, 20, sigma=3.0) + _gauss_blob(64, 45, 45, sigma=3.0)
    img /= img.max()
    m = adaptive_segment(img, min_component_size=10, max_component_size=200)
    _, n = label(m)
    assert n == 2


def test_adaptive_segment_too_small_component_filtered() -> None:
    img = np.zeros((64, 64))
    img[30, 30] = 1.0  # pojedynczy piksel — poniżej min_component_size
    m = adaptive_segment(img, min_component_size=10)
    assert m.sum() == 0


def test_adaptive_segment_too_large_filtered() -> None:
    img = _gauss_blob(64, 32, 32, sigma=10.0)
    img /= img.max()
    m = adaptive_segment(img, min_component_size=10, max_component_size=80)
    # Bardzo szeroka chmura przy niskim region_threshold_factor → komponent
    # przekracza max_size i znika.
    assert m.sum() == 0


def test_segment_batch_shape() -> None:
    batch = np.stack([_gauss_blob(64, 32, 32, 3.0) for _ in range(5)])
    batch /= batch.max()
    out = segment_batch(batch, min_component_size=10, max_component_size=200)
    assert out.shape == (5, 64, 64)
    assert out.dtype == np.uint8
