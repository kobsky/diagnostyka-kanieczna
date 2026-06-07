"""Loader danych UST: wczytuje 8 plików CSV (Data0..Data3, im/meas)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Oczekiwane liczności próbek per zbiór (znane z eksploracji danych).
EXPECTED_COUNTS: tuple[int, int, int, int] = (361, 77, 2835, 999)


def _load_pair(data_dir: Path, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Wczytuje parę plików Data{n}im.csv / Data{n}meas.csv i reshape'uje do (K,64,64) / (K,21,21)."""
    im_arr = pd.read_csv(data_dir / f"Data{n}im.csv", header=None).to_numpy()
    me_arr = pd.read_csv(data_dir / f"Data{n}meas.csv", header=None).to_numpy()

    # im: (64, 64*K) -> (K, 64, 64); obrazy sklejone kolumnowo.
    k_im = im_arr.shape[1] // 64
    masks = im_arr.reshape(64, k_im, 64).transpose(1, 0, 2).astype(np.float64)

    # meas: (21, 21*K) -> (K, 21, 21).
    k_me = me_arr.shape[1] // 21
    measurements = me_arr.reshape(21, k_me, 21).transpose(1, 0, 2).astype(np.float64)

    if k_im != k_me:
        raise ValueError(f"Niezgodna liczba próbek im/meas dla Data{n}: {k_im} vs {k_me}")
    return measurements, masks


class USTDataset:
    """Dataset 4272 próbek UST: pomiary ToF (21×21) + maski fantomów (64×64)."""

    def __init__(self, data_dir: Path | str, binarize_masks: bool = True) -> None:
        self.data_dir = Path(data_dir)
        self.binarize_masks = binarize_masks

        meas_parts: list[np.ndarray] = []
        mask_parts: list[np.ndarray] = []
        n_phantoms_parts: list[np.ndarray] = []
        for n in range(4):
            meas, masks = _load_pair(self.data_dir, n)
            meas_parts.append(meas)
            mask_parts.append(masks)
            n_phantoms_parts.append(np.full(meas.shape[0], n, dtype=np.int64))

        self.measurements: np.ndarray = np.concatenate(meas_parts, axis=0)
        masks_all = np.concatenate(mask_parts, axis=0)
        if binarize_masks:
            # Wartości 2 w Data2/Data3 (nakładanie fantomów) traktujemy jako 1.
            masks_all = (masks_all > 0).astype(np.float64)
        self.masks: np.ndarray = masks_all
        self.n_phantoms: np.ndarray = np.concatenate(n_phantoms_parts, axis=0)

    def __len__(self) -> int:
        return self.measurements.shape[0]

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray, int]:
        return self.measurements[idx], self.masks[idx], int(self.n_phantoms[idx])

    def get_by_class(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Zwraca (measurements, masks) dla próbek z dokładnie `n` fantomami."""
        sel = self.n_phantoms == n
        return self.measurements[sel], self.masks[sel]

    def summary(self) -> dict:
        """Podsumowanie datasetu — używane w notebooku i raporcie."""
        per_class = {int(n): int((self.n_phantoms == n).sum()) for n in range(4)}
        mask_pixels_per_class = {
            int(n): float(self.masks[self.n_phantoms == n].sum(axis=(1, 2)).mean())
            if per_class[n] > 0
            else 0.0
            for n in range(4)
        }
        return {
            "n_total": len(self),
            "n_per_class": per_class,
            "measurement_range": (
                float(self.measurements.min()),
                float(self.measurements.max()),
            ),
            "mask_pixels_per_class": mask_pixels_per_class,
        }
