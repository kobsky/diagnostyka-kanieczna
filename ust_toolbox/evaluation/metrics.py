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


def iou_per_sample(
    y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5
) -> np.ndarray:
    """
    IoU per próbka (bez uśredniania) — wektor (K,).

    Potrzebne do testów sparowanych (np. Wilcoxona), gdzie porównujemy
    rozkłady IoU dwóch metod próbka-po-próbce.
    """
    yt, _ = _ensure_batch(y_true)
    yp, _ = _ensure_batch(y_pred)
    yt_bin = (yt > 0.5).astype(bool)
    yp_bin = _binarize(yp, threshold).astype(bool)
    inter = (yt_bin & yp_bin).sum(axis=(1, 2))
    union = (yt_bin | yp_bin).sum(axis=(1, 2))
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0).astype(np.float64)


def count_components(mask: np.ndarray, min_size: int = 5) -> int:
    """
    Liczba spójnych komponentów w masce binarnej o powierzchni ≥ `min_size`.

    Pełni rolę estymatora liczby wykrytych fantomów: komponenty mniejsze niż
    `min_size` pikseli traktujemy jako szum, nie jako obiekt.

    Args:
        mask: maska 2D (64,64), wartości {0,1} lub ciągłe (>0 = obiekt).
        min_size: minimalny rozmiar komponentu w pikselach.

    Returns:
        Liczba komponentów (int).
    """
    lbl = label((mask > 0.5).astype(np.uint8))
    props = regionprops(lbl)
    return int(sum(1 for p in props if p.area >= min_size))


def image_entropy(
    image: np.ndarray, n_bins: int = 64, value_range: tuple[float, float] = (0.0, 1.0)
) -> float:
    """
    Entropia Shannona rozkładu wartości pikseli (w bitach).

    Mierzy "uporządkowanie" rekonstrukcji: obraz stały ma entropię 0,
    równomierny szum — entropię bliską maksymalnej (log2(n_bins)).
    Niska entropia przy zachowanym IoU wskazuje na zwarte, czytelne
    rekonstrukcje; wysoka — na rozproszony szum.

    Args:
        image: obraz 2D (lub dowolny array); brane są wszystkie wartości.
        n_bins: liczba binów histogramu.
        value_range: zakres wartości do binowania.

    Returns:
        Entropia w bitach (float).
    """
    hist, _ = np.histogram(image.ravel(), bins=n_bins, range=value_range)
    total = hist.sum()
    if total == 0:
        return 0.0
    p = hist / total
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def icc_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    ICC (Image Correlation Coefficient) — korelacja Pearsona pikseli
    rekonstrukcji i obrazu referencyjnego, liczona per próbka i uśredniana.

    Metryka spotykana w pracach o tomografii ultradźwiękowej — liczona tu
    dodatkowo (obok IoU/Dice/SSIM/MSE), żeby wyniki dało się zestawić
    z literaturą. Próbki o zerowej wariancji (np. pusta maska Data0 albo
    stała rekonstrukcja) mają korelację nieokreśloną — są pomijane.

    Returns:
        Średnia korelacja po próbkach z określoną korelacją; NaN, jeśli
        żadna próbka nie ma określonej korelacji.
    """
    yt, _ = _ensure_batch(y_true)
    yp, _ = _ensure_batch(y_pred)
    vals: list[float] = []
    for k in range(yt.shape[0]):
        a = yt[k].ravel().astype(np.float64)
        b = yp[k].ravel().astype(np.float64)
        if a.std() < 1e-12 or b.std() < 1e-12:
            continue
        vals.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(vals)) if vals else float("nan")


def rie(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    RIE (Relative Image Error) — względny błąd rekonstrukcji w normie L2:
    ||I_rec − I_ref||₂ / ||I_ref||₂, per próbka, uśredniany po batchu.

    Niższe = lepsze; 0 oznacza idealną rekonstrukcję, 1 — błąd rzędu
    energii obrazu referencyjnego. Próbki z pustym obrazem referencyjnym
    (||I_ref|| = 0, czyli Data0) są pomijane — RIE jest dla nich nieokreślone.

    Returns:
        Średnie RIE po próbkach z niepustą referencją; NaN, jeśli brak takich.
    """
    yt, _ = _ensure_batch(y_true)
    yp, _ = _ensure_batch(y_pred)
    norms_true = np.linalg.norm(yt.reshape(yt.shape[0], -1), axis=1)
    norms_err = np.linalg.norm((yp - yt).reshape(yt.shape[0], -1), axis=1)
    valid = norms_true > 1e-12
    if not valid.any():
        return float("nan")
    return float((norms_err[valid] / norms_true[valid]).mean())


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
