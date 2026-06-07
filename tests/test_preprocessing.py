"""Testy preprocessingu: outliers, m_NULL, delta."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.preprocessing.delta import compute_delta, flatten_measurement
from ust_toolbox.preprocessing.null_measurement import (
    estimate_noise_std,
    estimate_null_measurement,
)
from ust_toolbox.preprocessing.outliers import (
    clip_outliers,
    preprocess_measurements,
    symmetric_imputation,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def dataset() -> USTDataset:
    return USTDataset(data_dir=DATA_DIR)


@pytest.fixture(scope="module")
def m_null(dataset: USTDataset) -> np.ndarray:
    data0_meas, _ = dataset.get_by_class(0)
    return estimate_null_measurement(preprocess_measurements(data0_meas))


def test_symmetric_imputation_replaces_outlier() -> None:
    M = np.full((21, 21), 120.0)
    np.fill_diagonal(M, 0.0)
    M[0, 5] = 32021.0
    M[5, 0] = 120.0
    out = symmetric_imputation(M)
    assert out[0, 5] == pytest.approx(120.0)


def test_clip_outliers() -> None:
    M = np.array([[0.0, 500.0], [250.0, 0.0]])
    out = clip_outliers(M, max_value=300.0)
    assert out.max() <= 300.0


def test_preprocess_pipeline_no_outliers(dataset: USTDataset) -> None:
    processed = preprocess_measurements(dataset.measurements)
    assert processed.max() <= 300.0


def test_null_measurement_shape(m_null: np.ndarray) -> None:
    assert m_null.shape == (21, 21)


def test_null_measurement_diagonal_zero(m_null: np.ndarray) -> None:
    assert np.allclose(np.diagonal(m_null), 0.0)


def test_null_measurement_mean(m_null: np.ndarray) -> None:
    iu = np.triu_indices(21, k=1)
    avg = m_null[iu].mean()
    assert 110.0 <= avg <= 130.0  # ~120 ms ±10


def test_compute_delta_zero_for_null(m_null: np.ndarray) -> None:
    delta = compute_delta(m_null, m_null)
    assert np.linalg.norm(delta) < 5.0


def test_flatten_symmetric_size() -> None:
    M = np.random.rand(21, 21)
    assert flatten_measurement(M, symmetric=True).shape == (210,)


def test_flatten_full_size() -> None:
    M = np.random.rand(21, 21)
    assert flatten_measurement(M, symmetric=False).shape == (420,)


def test_noise_std_shape(dataset: USTDataset) -> None:
    data0, _ = dataset.get_by_class(0)
    std = estimate_noise_std(preprocess_measurements(data0))
    assert std.shape == (21, 21)
