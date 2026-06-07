"""Pomiar referencyjny m_NULL: średnia po próbkach pustej sondy (Data0)."""
from __future__ import annotations

import numpy as np


def estimate_null_measurement(measurements_data0: np.ndarray) -> np.ndarray:
    """
    Estymuje m_NULL jako średnią po wszystkich powtórzeniach pomiaru pustej sondy.

    Args:
        measurements_data0: shape (K, 21, 21) — próbki z Data0 (zalecane: po
            preprocessingu outlierów).

    Returns:
        m_NULL: shape (21, 21).
    """
    if measurements_data0.ndim != 3 or measurements_data0.shape[1:] != (21, 21):
        raise ValueError(
            f"Oczekiwano kształtu (K,21,21), otrzymano {measurements_data0.shape}"
        )
    return measurements_data0.mean(axis=0)


def estimate_noise_std(measurements_data0: np.ndarray) -> np.ndarray:
    """Odchylenie standardowe szumu pomiarowego per para czujników (21×21)."""
    return measurements_data0.std(axis=0, ddof=1)
