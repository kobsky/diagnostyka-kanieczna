"""Δm = M - m_NULL oraz spłaszczanie macierzy pomiarowej do wektora."""
from __future__ import annotations

import numpy as np


def compute_delta(M: np.ndarray, m_null: np.ndarray) -> np.ndarray:
    """
    Δm = M - m_NULL. Działa dla pojedynczej macierzy (21,21) lub batcha (K,21,21).
    """
    if M.shape[-2:] != (21, 21) or m_null.shape != (21, 21):
        raise ValueError(
            f"Niezgodne kształty: M={M.shape}, m_null={m_null.shape}"
        )
    return M - m_null


def flatten_measurement(M: np.ndarray, symmetric: bool = True) -> np.ndarray:
    """
    Spłaszcza macierz pomiarową do wektora pomijając diagonalę.

    Args:
        M: shape (21,21) lub batch (K,21,21).
        symmetric: True → górny trójkąt bez diagonali (210 elementów);
                   False → wszystkie pary i≠j (420 elementów).

    Returns:
        Wektor (210,)/(420,) lub batch (K,210)/(K,420).
    """
    if M.shape[-2:] != (21, 21):
        raise ValueError(f"Oczekiwano (...,21,21), otrzymano {M.shape}")

    if symmetric:
        i, j = np.triu_indices(21, k=1)  # 210 par
    else:
        i, j = np.where(~np.eye(21, dtype=bool))  # 420 par

    return M[..., i, j]
