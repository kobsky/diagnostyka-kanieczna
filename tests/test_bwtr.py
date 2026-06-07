"""Testy BWTRReconstructor."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.physics.sensitivity_matrix import load_chosen_S
from ust_toolbox.preprocessing.null_measurement import estimate_null_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.reconstructors.base import BaseReconstructor
from ust_toolbox.reconstructors.bwtr import BWTRReconstructor

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CONFIG = Path(__file__).resolve().parents[1] / "experiments" / "chosen_S_config.json"


@pytest.fixture(scope="module")
def fitted_bwtr() -> BWTRReconstructor:
    ds = USTDataset(data_dir=DATA_DIR)
    S, _ = load_chosen_S(CONFIG)
    d0, _ = ds.get_by_class(0)
    m_null = estimate_null_measurement(preprocess_measurements(d0))
    rec = BWTRReconstructor(S=S, m_null=m_null, block_size=8, n_coefficients=3)
    rec.fit(np.empty((0, 21, 21)), np.empty((0, 64, 64)))  # bez tuningu val
    return rec


def test_bwtr_inherits_base(fitted_bwtr: BWTRReconstructor) -> None:
    assert isinstance(fitted_bwtr, BaseReconstructor)


def test_bwtr_predict_shape_modes(fitted_bwtr: BWTRReconstructor) -> None:
    M = np.full((21, 21), 120.0)
    np.fill_diagonal(M, 0.0)
    raw = fitted_bwtr.predict(M, mode="raw")
    seg = fitted_bwtr.predict(M, mode="segmented")
    assert raw.shape == (64, 64)
    assert seg.shape == (64, 64)
    M_batch = np.stack([M, M])
    assert fitted_bwtr.predict_batch(M_batch, mode="raw").shape == (2, 64, 64)
    assert fitted_bwtr.predict_batch(M_batch, mode="segmented").shape == (2, 64, 64)


def test_bwtr_output_range(fitted_bwtr: BWTRReconstructor) -> None:
    ds = USTDataset(data_dir=DATA_DIR)
    d1m, _ = ds.get_by_class(1)
    raw = fitted_bwtr.predict_batch(d1m[:5], mode="raw")
    assert raw.min() >= 0.0 and raw.max() <= 1.0


def test_bwtr_jdct_shape(fitted_bwtr: BWTRReconstructor) -> None:
    assert fitted_bwtr._J_DCT.shape == (210, 192)


def test_bwtr_jdct_overdetermined(fitted_bwtr: BWTRReconstructor) -> None:
    h = fitted_bwtr.get_hyperparameters()
    assert h["overdetermined"] is True
    assert h["cond_J_with_lambda"] < 1000.0


def test_bwtr_empty_probe(fitted_bwtr: BWTRReconstructor) -> None:
    out = fitted_bwtr.predict(fitted_bwtr.m_null, mode="raw")
    # Δm ≈ 0 → predykcja praktycznie bez struktury (mała wariancja).
    assert out.std() < 0.3


def test_bwtr_different_n_coefficients() -> None:
    # n_coef=6 → 64 bloki × 6 = 384 niewiadome > 210 pomiarów: niedookreślony.
    ds = USTDataset(data_dir=DATA_DIR)
    S, _ = load_chosen_S(CONFIG)
    d0, _ = ds.get_by_class(0)
    m_null = estimate_null_measurement(preprocess_measurements(d0))
    rec = BWTRReconstructor(S=S, m_null=m_null, block_size=8, n_coefficients=6)
    rec.fit(np.empty((0, 21, 21)), np.empty((0, 64, 64)))
    assert rec._J_DCT.shape == (210, 384)
    h = rec.get_hyperparameters()
    assert h["overdetermined"] is False


def test_bwtr_with_postprocessing_off(fitted_bwtr: BWTRReconstructor) -> None:
    fitted_bwtr.use_postprocessing = False
    fitted_bwtr.simple_threshold = 0.4
    ds = USTDataset(data_dir=DATA_DIR)
    d1m, _ = ds.get_by_class(1)
    seg = fitted_bwtr.predict_batch(d1m[:3], mode="segmented")
    raw = fitted_bwtr.predict_batch(d1m[:3], mode="raw")
    expected = (raw > 0.4).astype(np.uint8)
    assert np.array_equal(seg, expected)
