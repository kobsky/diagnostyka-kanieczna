"""Testy geometrii sondy UST."""
from __future__ import annotations

import numpy as np
import pytest

from ust_toolbox.physics.geometry import ProbeGeometry


@pytest.fixture
def geo() -> ProbeGeometry:
    return ProbeGeometry()


def test_n_sensors(geo: ProbeGeometry) -> None:
    assert geo.sensor_positions.shape == (21, 2)


def test_sensors_on_circle(geo: ProbeGeometry) -> None:
    pos = geo.sensor_positions
    cy, cx = geo.center
    distances = np.sqrt((pos[:, 0] - cy) ** 2 + (pos[:, 1] - cx) ** 2)
    assert np.all(np.abs(distances - geo.radius) < 0.5)


def test_sensors_equiangular(geo: ProbeGeometry) -> None:
    pos = geo.sensor_positions
    cy, cx = geo.center
    angles = np.arctan2(-(pos[:, 0] - cy), pos[:, 1] - cx)  # konwencja CCW
    # Sortujemy i sprawdzamy różnice modulo 2π.
    diffs = np.diff(np.sort(angles))
    expected = 2 * np.pi / 21
    assert np.allclose(diffs, expected, atol=1e-6)


def test_sensors_in_grid(geo: ProbeGeometry) -> None:
    pos = geo.sensor_positions
    assert pos.min() >= 0.0
    assert pos.max() < 64.0


def test_n_pairs_symmetric(geo: ProbeGeometry) -> None:
    assert len(geo.sensor_pairs(symmetric=True)) == 210


def test_n_pairs_full(geo: ProbeGeometry) -> None:
    assert len(geo.sensor_pairs(symmetric=False)) == 420


def test_angle_offset_rotates_sensors() -> None:
    """Czujnik 0 z angle_offset=π powinien być po lewej (col < center)."""
    geo = ProbeGeometry(angle_offset=np.pi)
    p0 = geo.sensor_positions[0]
    assert p0[1] < geo.center[1]
    # row blisko cy
    assert abs(p0[0] - geo.center[0]) < 0.5


def test_direction_cw_reverses_order() -> None:
    """CW vs CCW: czujniki są lustrzanym odbiciem względem osi czujnika 0."""
    g_ccw = ProbeGeometry(direction="CCW")
    g_cw = ProbeGeometry(direction="CW")
    p_ccw = g_ccw.sensor_positions
    p_cw = g_cw.sensor_positions
    # Czujnik 0 ten sam
    assert np.allclose(p_ccw[0], p_cw[0])
    # Czujnik k (k>0) w CW == czujnik (21-k) w CCW (modulo rotacji startowej).
    for k in range(1, 21):
        assert np.allclose(p_cw[k], p_ccw[21 - k], atol=1e-9)


def test_from_calibration_consistency() -> None:
    """Po kalibracji m_null odzyskane pozycje dają macierz odległości skorelowaną z m_null."""
    from pathlib import Path

    from ust_toolbox.data.loader import USTDataset
    from ust_toolbox.preprocessing.null_measurement import estimate_null_measurement
    from ust_toolbox.preprocessing.outliers import preprocess_measurements

    data_dir = Path(__file__).resolve().parents[1] / "data"
    ds = USTDataset(data_dir=data_dir)
    d0, _ = ds.get_by_class(0)
    m_null = estimate_null_measurement(preprocess_measurements(d0))

    geo = ProbeGeometry.from_calibration(m_null)
    pos = geo.sensor_positions
    # Macierz odległości euklidesowych między pozycjami.
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    iu = np.triu_indices(21, k=1)
    corr = np.corrcoef(dist[iu], m_null[iu])[0, 1]
    assert corr > 0.95, f"corr m_null↔dist po kalibracji = {corr}"
