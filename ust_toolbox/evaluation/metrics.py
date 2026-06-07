"""Metryki jakości rekonstrukcji tomogramów UST: IoU, Dice, SSIM, MSE, błąd pozycji."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.measure import label, regionprops
from skimage.metrics import structural_similarity as _ssim


def _ensure_batch(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Dodaje wymiar batcha jeśli go nie ma. Zwraca (arr_3d, was_single)."""
    if arr.ndim == 2:
        return arr[None, ...], True
    return arr, False


def _binarize(arr: np.ndarray, threshold: float) -> np.ndarray:
    """Binaryzacja przez próg."""
    return (arr >= threshold).astype(np.float64)


def iou(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> float:
    """
    Intersection over Union dla binarnej segmentacji.

    Konwencja: jeśli wejście jest batchem (K,64,64), zwraca średnie IoU
    po próbkach (próbki z pustym union liczone jako 1.0 — zgadzają się trywialnie).
    """
    yt, single = _ensure_batch(y_true)
    yp, _ = _ensure_batch(y_pred)
    yt_bin = (yt > 0.5).astype(bool)
    yp_bin = _binarize(yp, threshold).astype(bool)
    inter = (yt_bin & yp_bin).sum(axis=(1, 2))
    union = (yt_bin | yp_bin).sum(axis=(1, 2))
    # Dla pustego union: 1.0 (pełna zgodność na braku obiektu).
    vals = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    return float(vals[0]) if single else float(vals.mean())


def dice(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> float:
    """Dice coefficient = 2·|A∩B| / (|A|+|B|). Konwencja jak w `iou`."""
    yt, single = _ensure_batch(y_true)
    yp, _ = _ensure_batch(y_pred)
    yt_bin = (yt > 0.5).astype(bool)
    yp_bin = _binarize(yp, threshold).astype(bool)
    inter = (yt_bin & yp_bin).sum(axis=(1, 2))
    total = yt_bin.sum(axis=(1, 2)) + yp_bin.sum(axis=(1, 2))
    vals = np.where(total > 0, 2.0 * inter / np.maximum(total, 1), 1.0)
    return float(vals[0]) if single else float(vals.mean())


def ssim_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """SSIM (skimage). Dla batcha — średnia po próbkach."""
    yt, single = _ensure_batch(y_true)
    yp, _ = _ensure_batch(y_pred)
    vals = np.array([
        _ssim(yt[i], yp[i], data_range=max(yp[i].max() - yp[i].min(), 1e-12))
        for i in range(yt.shape[0])
    ])
    return float(vals[0]) if single else float(vals.mean())


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MSE per piksel, średnia po batchu."""
    yt, single = _ensure_batch(y_true)
    yp, _ = _ensure_batch(y_pred)
    vals = ((yt - yp) ** 2).mean(axis=(1, 2))
    return float(vals[0]) if single else float(vals.mean())


def _centroids(binary: np.ndarray, max_phantoms: int) -> np.ndarray:
    """Centroidy największych `max_phantoms` komponentów (row, col)."""
    lbl = label(binary)
    props = regionprops(lbl)
    if not props:
        return np.zeros((0, 2), dtype=np.float64)
    props.sort(key=lambda p: -p.area)
    props = props[:max_phantoms]
    return np.array([p.centroid for p in props], dtype=np.float64)


def phantom_position_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5,
    max_phantoms: int = 3,
) -> dict:
    """
    Błąd lokalizacji fantomów (Hungarian matching centroidów).

    Returns:
        dict: 'mean_error_px', 'n_true_phantoms', 'n_pred_phantoms', 'detection_rate'.
    """
    yt, _ = _ensure_batch(y_true)
    yp, _ = _ensure_batch(y_pred)
    errors: list[float] = []
    n_true_total = 0
    n_pred_total = 0
    n_matched_total = 0
    for k in range(yt.shape[0]):
        ct = _centroids((yt[k] > 0.5).astype(np.uint8), max_phantoms)
        cp = _centroids(_binarize(yp[k], threshold).astype(np.uint8), max_phantoms)
        n_true_total += len(ct)
        n_pred_total += len(cp)
        if len(ct) == 0 or len(cp) == 0:
            continue
        D = np.linalg.norm(ct[:, None, :] - cp[None, :, :], axis=2)
        ri, ci = linear_sum_assignment(D)
        n_matched_total += len(ri)
        errors.extend(D[ri, ci].tolist())
    return {
        "mean_error_px": float(np.mean(errors)) if errors else float("nan"),
        "n_true_phantoms": int(n_true_total),
        "n_pred_phantoms": int(n_pred_total),
        "detection_rate": (
            float(n_matched_total / n_true_total) if n_true_total > 0 else 0.0
        ),
    }


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred_raw: np.ndarray,
    y_pred_segmented: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict:
    """
    Zbiorcze API metryk.

    Args:
        y_true: GT binarne (K,64,64) lub (64,64).
        y_pred_raw: ciągła predykcja [0,1] (do SSIM, MSE).
        y_pred_segmented: binarna predykcja {0,1} (do IoU, Dice, phantom_error).
            Jeśli None — używamy `y_pred_raw > threshold`.
        threshold: próg jeśli y_pred_segmented=None.
    """
    seg = y_pred_segmented if y_pred_segmented is not None else (y_pred_raw > threshold)
    return {
        "iou": iou(y_true, seg, threshold=0.5),
        "dice": dice(y_true, seg, threshold=0.5),
        "ssim": ssim_score(y_true, y_pred_raw),
        "mse": mse(y_true, y_pred_raw),
        "phantom_error": phantom_position_error(y_true, seg, threshold=0.5),
    }
