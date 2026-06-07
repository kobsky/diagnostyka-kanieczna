"""Outliery w macierzy pomiarowej ToF: imputacja symetryczna + clip fallback."""
from __future__ import annotations

import numpy as np


def symmetric_imputation(M: np.ndarray, threshold: float = 300.0) -> np.ndarray:
    """
    Imputacja symetryczna outlierów: M[A,B] := M[B,A], jeśli M[A,B] > threshold
    oraz M[B,A] <= threshold. Fizyczna podstawa: zasada wzajemności fal (ToF
    A→B ≈ B→A w jednorodnym ośrodku, różnice elektroniki rzędu ~2 ms).

    Akceptuje pojedynczą macierz (21,21) lub batch (K,21,21).
    """
    out = M.astype(np.float64, copy=True)
    if out.ndim == 2:
        out = out[None, ...]
        squeeze = True
    else:
        squeeze = False

    transposed = out.transpose(0, 2, 1)
    bad = out > threshold
    can_replace = bad & (transposed <= threshold)
    out[can_replace] = transposed[can_replace]

    return out[0] if squeeze else out


def clip_outliers(M: np.ndarray, max_value: float = 300.0) -> np.ndarray:
    """Twardy clip wartości do `max_value`. Fallback dla obustronnych outlierów."""
    return np.minimum(M, max_value).astype(np.float64, copy=False)


def preprocess_measurements(M: np.ndarray, threshold: float = 300.0) -> np.ndarray:
    """
    Pełny pipeline preprocessingu pomiarów (używany przez CURI, Tikhonow, BWTR).

    Kroki:
        1. Imputacja symetryczna outlierów wartością z drugiej strony pary.
        2. Clip pozostałych outlierów (obustronnych) do `threshold`.
    """
    return clip_outliers(symmetric_imputation(M, threshold), threshold)
