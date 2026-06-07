"""Testy metryk."""
from __future__ import annotations

import numpy as np

from ust_toolbox.evaluation.metrics import (
    compute_all_metrics,
    dice,
    iou,
    mse,
    phantom_position_error,
    ssim_score,
)


def _disk(grid: int, cy: int, cx: int, r: int) -> np.ndarray:
    yy, xx = np.mgrid[0:grid, 0:grid]
    return ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r).astype(np.float64)


def test_iou_identical_masks() -> None:
    m = _disk(64, 32, 32, 10)
    assert iou(m, m) == 1.0


def test_iou_disjoint_masks() -> None:
    a = _disk(64, 10, 10, 5)
    b = _disk(64, 50, 50, 5)
    assert iou(a, b) == 0.0


def test_iou_half_overlap() -> None:
    # Dwa kwadraty 10×10, każdy ma 100 px, intersection = 50, union = 150 → 1/3.
    a = np.zeros((64, 64))
    b = np.zeros((64, 64))
    a[20:30, 20:30] = 1
    b[20:30, 25:35] = 1
    val = iou(a, b)
    assert abs(val - 1.0 / 3.0) < 1e-9


def test_dice_identical() -> None:
    m = _disk(64, 32, 32, 10)
    assert dice(m, m) == 1.0


def test_dice_vs_iou_relation() -> None:
    rng = np.random.default_rng(0)
    for _ in range(10):
        a = (rng.random((64, 64)) > 0.7).astype(np.float64)
        b = (rng.random((64, 64)) > 0.7).astype(np.float64)
        assert dice(a, b) >= iou(a, b) - 1e-9


def test_ssim_identical() -> None:
    rng = np.random.default_rng(1)
    img = rng.random((64, 64))
    assert ssim_score(img, img) > 0.9999


def test_mse_zero_for_identical() -> None:
    rng = np.random.default_rng(2)
    img = rng.random((64, 64))
    assert mse(img, img) == 0.0


def test_phantom_position_error_perfect() -> None:
    m = _disk(64, 30, 40, 4)
    res = phantom_position_error(m, m)
    assert res["mean_error_px"] < 1e-9
    assert res["detection_rate"] == 1.0


def test_phantom_position_error_shifted() -> None:
    m_true = _disk(64, 30, 40, 4)
    m_pred = _disk(64, 30, 43, 4)  # przesuniecie o 3 px w col
    res = phantom_position_error(m_true, m_pred)
    assert abs(res["mean_error_px"] - 3.0) < 0.5


def test_compute_all_metrics_structure() -> None:
    m = _disk(64, 32, 32, 5)
    out = compute_all_metrics(m, m)
    assert set(out.keys()) == {"iou", "dice", "ssim", "mse", "phantom_error"}
