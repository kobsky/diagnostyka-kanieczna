"""Testy metryk uzupełniających: image_entropy, count_components, iou_per_sample."""
from __future__ import annotations

import numpy as np

from ust_toolbox.evaluation.metrics import (
    count_components,
    image_entropy,
    iou_per_sample,
)


# --------------------------- image_entropy --------------------------------- #
def test_entropy_constant_image_is_zero() -> None:
    """Obraz stały — cała masa w jednym binie — entropia = 0."""
    img = np.full((64, 64), 0.5)
    assert image_entropy(img) == 0.0


def test_entropy_uniform_noise_greater_than_binary() -> None:
    """Szum jednorodny ma wyższą entropię niż obraz binarny {0,1}."""
    rng = np.random.default_rng(0)
    noise = rng.random((64, 64))               # wartości rozłożone na [0,1]
    binary = (rng.random((64, 64)) < 0.5).astype(float)  # tylko 0 i 1
    assert image_entropy(noise) > image_entropy(binary)


def test_entropy_uniform_noise_near_max() -> None:
    """Szum jednorodny zbliża się do maksimum log2(n_bins)."""
    rng = np.random.default_rng(1)
    noise = rng.random((256, 256))
    assert image_entropy(noise, n_bins=64) > 0.9 * np.log2(64)


# --------------------------- count_components ------------------------------ #
def test_count_components_two_separate_blobs() -> None:
    """Dwa rozłączne bloki → 2 komponenty."""
    mask = np.zeros((64, 64))
    mask[5:15, 5:15] = 1.0
    mask[40:50, 40:50] = 1.0
    assert count_components(mask, min_size=5) == 2


def test_count_components_filters_small_noise() -> None:
    """Pojedynczy piksel poniżej progu min_size nie jest liczony jako obiekt."""
    mask = np.zeros((64, 64))
    mask[30:40, 30:40] = 1.0   # blok 100 px
    mask[0, 0] = 1.0           # szum 1 px
    assert count_components(mask, min_size=5) == 1


def test_count_components_empty_mask() -> None:
    """Pusta maska → 0 komponentów."""
    assert count_components(np.zeros((64, 64)), min_size=5) == 0


# --------------------------- iou_per_sample -------------------------------- #
def test_iou_per_sample_shape_and_values() -> None:
    """Wektor IoU per próbka: identyczne maski → 1.0, rozłączne → 0.0."""
    yt = np.zeros((2, 64, 64))
    yt[0, 10:20, 10:20] = 1.0
    yt[1, 30:40, 30:40] = 1.0
    yp = yt.copy()
    vals = iou_per_sample(yt, yp)
    assert vals.shape == (2,)
    assert np.allclose(vals, 1.0)

    yp_disjoint = np.zeros_like(yt)
    yp_disjoint[0, 50:60, 50:60] = 1.0
    yp_disjoint[1, 0:10, 0:10] = 1.0
    vals2 = iou_per_sample(yt, yp_disjoint)
    assert np.allclose(vals2, 0.0)
