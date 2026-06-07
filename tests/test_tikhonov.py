"""Testy TikhonovReconstructor."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.physics.sensitivity_matrix import load_chosen_S
from ust_toolbox.preprocessing.null_measurement import estimate_null_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.reconstructors.base import BaseReconstructor
from ust_toolbox.reconstructors.tikhonov import TikhonovReconstructor

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CONFIG = Path(__file__).resolve().parents[1] / "experiments" / "chosen_S_config.json"


@pytest.fixture(scope="module")
def fitted_tikh() -> TikhonovReconstructor:
    ds = USTDataset(data_dir=DATA_DIR)
    S, _ = load_chosen_S(CONFIG)
    d0, _ = ds.get_by_class(0)
    m_null = estimate_null_measurement(preprocess_measurements(d0))
    rec = TikhonovReconstructor(S=S, m_null=m_null, target_cond=100.0)
    rec.fit(np.empty((0, 21, 21)), np.empty((0, 64, 64)))
    return rec


def test_tikhonov_inherits_base(fitted_tikh: TikhonovReconstructor) -> None:
    assert isinstance(fitted_tikh, BaseReconstructor)


def test_tikhonov_predict_shape_single(fitted_tikh: TikhonovReconstructor) -> None:
    M = np.full((21, 21), 120.0)
    np.fill_diagonal(M, 0.0)
    assert fitted_tikh.predict(M).shape == (64, 64)


def test_tikhonov_predict_shape_batch(fitted_tikh: TikhonovReconstructor) -> None:
    M = np.full((4, 21, 21), 120.0)
    for k in range(4):
        np.fill_diagonal(M[k], 0.0)
    assert fitted_tikh.predict_batch(M).shape == (4, 64, 64)


def test_tikhonov_lambda_auto_positive(fitted_tikh: TikhonovReconstructor) -> None:
    assert fitted_tikh.lambda_ > 0


def test_tikhonov_output_range(fitted_tikh: TikhonovReconstructor) -> None:
    ds = USTDataset(data_dir=DATA_DIR)
    d1m, _ = ds.get_by_class(1)
    out = fitted_tikh.predict_batch(d1m[:5])
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_tikhonov_empty_probe(fitted_tikh: TikhonovReconstructor) -> None:
    out = fitted_tikh.predict(fitted_tikh.m_null)
    assert out.std() < 0.3


def test_tikhonov_target_cond_effect() -> None:
    ds = USTDataset(data_dir=DATA_DIR)
    S, _ = load_chosen_S(CONFIG)
    d0, _ = ds.get_by_class(0)
    m_null = estimate_null_measurement(preprocess_measurements(d0))
    r1 = TikhonovReconstructor(S=S, m_null=m_null, target_cond=50.0)
    r1.fit(np.empty((0, 21, 21)), np.empty((0, 64, 64)))
    r2 = TikhonovReconstructor(S=S, m_null=m_null, target_cond=500.0)
    r2.fit(np.empty((0, 21, 21)), np.empty((0, 64, 64)))
    # Większy target_cond → mniejsza regularyzacja → mniejsze λ.
    assert r2.lambda_ < r1.lambda_


def test_tikhonov_cached_K(fitted_tikh: TikhonovReconstructor) -> None:
    assert fitted_tikh._K is not None
    assert fitted_tikh._K.shape == (4096, 210)
