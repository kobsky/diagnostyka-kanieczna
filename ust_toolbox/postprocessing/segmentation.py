"""Segmentacja adaptywna tomogramu (peak detection + lokalny próg + morfologia)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_opening,
    generate_binary_structure,
    label,
)
from skimage.feature import peak_local_max


def adaptive_segment(
    tomogram_raw: np.ndarray,
    min_peak_distance: int = 5,
    relative_peak_threshold: float = 0.4,
    region_threshold_factor: float = 0.5,
    min_component_size: int = 15,
    max_component_size: int = 150,
    morph_opening_radius: int = 1,
) -> np.ndarray:
    """
    Segmentacja adaptywna: lokalne maksima → progowanie per peak → morfologia → filtr rozmiaru.

    Args:
        tomogram_raw: rekonstrukcja ciągła [0,1], shape (64, 64).
        min_peak_distance: minimalna odległość między pikami (px).
        relative_peak_threshold: piki ≥ rel * global_max.
        region_threshold_factor: region = piksele ≥ factor * peak_value (per peak).
        min_component_size, max_component_size: dopuszczalny rozmiar fantomu.
        morph_opening_radius: liczba iteracji opening (czyszczenie szumu).

    Returns:
        Maska binarna (64, 64) dtype uint8.
    """
    if tomogram_raw.max() <= 1e-9:
        return np.zeros_like(tomogram_raw, dtype=np.uint8)

    peaks = peak_local_max(
        tomogram_raw,
        min_distance=min_peak_distance,
        threshold_rel=relative_peak_threshold,
    )
    if len(peaks) == 0:
        return np.zeros_like(tomogram_raw, dtype=np.uint8)

    # Per-peak threshold: piksele ≥ factor·peak_value tworzą region wokół piku.
    # Uwaga: różne piki mogą się dzielić obszarem — OR-ujemy maski.
    mask = np.zeros_like(tomogram_raw, dtype=bool)
    for (r, c) in peaks:
        peak_value = float(tomogram_raw[r, c])
        local_threshold = region_threshold_factor * peak_value
        mask |= tomogram_raw >= local_threshold

    struct = generate_binary_structure(2, 1)
    for _ in range(max(0, morph_opening_radius)):
        mask = binary_opening(mask, struct)
    mask = binary_closing(mask, struct)

    # Filtr rozmiaru komponentów.
    lbl, n_components = label(mask)
    for i in range(1, n_components + 1):
        size = int((lbl == i).sum())
        if size < min_component_size or size > max_component_size:
            mask[lbl == i] = False

    return mask.astype(np.uint8)


def segment_batch(tomograms_raw: np.ndarray, **kwargs) -> np.ndarray:
    """Wsadowa segmentacja (K, 64, 64) → (K, 64, 64) uint8."""
    out = np.zeros_like(tomograms_raw, dtype=np.uint8)
    for k in range(tomograms_raw.shape[0]):
        out[k] = adaptive_segment(tomograms_raw[k], **kwargs)
    return out
