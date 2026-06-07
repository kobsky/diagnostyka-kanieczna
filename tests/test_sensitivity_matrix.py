"""Testy macierzy wrażliwości i forward modelu."""
from __future__ import annotations

import numpy as np
import pytest

from ust_toolbox.physics.geometry import ProbeGeometry
from ust_toolbox.physics.sensitivity_matrix import (
    build_sensitivity_matrix,
    forward_predict,
    rasterize_line,
)


@pytest.fixture
def geo() -> ProbeGeometry:
    return ProbeGeometry()


def test_rasterize_line_endpoints() -> None:
    m = rasterize_line((0.0, 0.0), (0.0, 10.0), grid_size=64, width=1.0)
    # Wiersz 0 powinien mieć niezerowe wartości na pierwszych ~11 kolumnach.
    assert m[0, :11].sum() > 0
    # Inne wiersze (daleko) zerowe.
    assert m[10:, :].sum() == 0


def test_sensitivity_matrix_shape_symmetric(geo: ProbeGeometry) -> None:
    S = build_sensitivity_matrix(geo, width=1.0)
    assert S.shape == (210, 4096)


def test_sensitivity_matrix_shape_full(geo: ProbeGeometry) -> None:
    S = build_sensitivity_matrix(geo, width=1.0, symmetric=False)
    assert S.shape == (420, 4096)


def test_sensitivity_matrix_nonzero(geo: ProbeGeometry) -> None:
    S = build_sensitivity_matrix(geo, width=1.0)
    nnz_per_row = (S > 0).sum(axis=1)
    assert nnz_per_row.min() > 5  # każdy promień min. kilka pikseli


def test_forward_predict_shape(geo: ProbeGeometry) -> None:
    S = build_sensitivity_matrix(geo, width=1.0)
    masks = np.zeros((5, 64, 64))
    masks[:, 30:34, 30:34] = 1.0
    pred = forward_predict(S, masks)
    assert pred.shape == (5, 21, 21)


def test_forward_predict_empty_mask(geo: ProbeGeometry) -> None:
    S = build_sensitivity_matrix(geo, width=1.0)
    m_null = np.full((21, 21), 120.0)
    np.fill_diagonal(m_null, 0.0)
    masks = np.zeros((1, 64, 64))
    pred = forward_predict(S, masks, m_null=m_null)
    assert np.allclose(pred[0], m_null)
