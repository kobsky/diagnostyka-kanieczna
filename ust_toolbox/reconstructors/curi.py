"""Rekonstruktor CURI (Combined Upsampled Ray Integration) — Wykład 2."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_laplace

from ust_toolbox.evaluation.metrics import iou as _iou
from ust_toolbox.physics.sensitivity_matrix import load_chosen_S
from ust_toolbox.postprocessing.segmentation import adaptive_segment, segment_batch
from ust_toolbox.preprocessing.delta import flatten_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.reconstructors.base import BaseReconstructor, ReconstructionMode

DEFAULT_LOG_SIGMA_GRID = (1.0, 2.0, 3.0, 4.0)
DEFAULT_SMOOTH_SIGMA_GRID = (0.5, 1.0, 1.5, 2.0)
DEFAULT_PEAK_THRESH_GRID = (0.2, 0.3, 0.4, 0.5)
DEFAULT_REGION_FACTOR_GRID = (0.3, 0.4, 0.5, 0.6)


class CURIReconstructor(BaseReconstructor):
    """
    CURI = RI (backprojekcja S.T·Δm) + C (filtr LoG) + U (wygładzanie + segmentacja).

    Pipeline raw:
        1. ΔM = preprocess_measurements(M) - m_null
        2. Δm_vec = flatten_measurement (210 elementów, górny trójkąt)
        3. I_raw = sign · (S.T @ Δm_vec), opcj. normalizacja per piksel
        4. I_log = -gaussian_laplace(I_raw, sigma=log_sigma)
        5. I_smooth = gaussian_filter(I_log, sigma=smooth_sigma)
        6. Normalizacja per próbka do [0,1].

    Pipeline segmented:
        raw → adaptive_segment (peak detection + lokalny próg + morfologia + filtr rozmiaru).

    Tunowane w `fit()`: `sign`, `log_sigma`, `smooth_sigma` (rdzeń) oraz parametry
    postprocessingu. Znak `sign` zależy od złożenia konwencji (kierunek Δm,
    normalizacja per-piksel, konwencja LoG), więc jest wyznaczany empirycznie na
    walidacji z siatki {-1, +1}, a nie zakładany a priori.
    """

    def __init__(
        self,
        S: np.ndarray | None = None,
        m_null: np.ndarray | None = None,
        log_sigma: float = 2.0,
        smooth_sigma: float = 1.0,
        normalize_per_pixel: bool = True,
        sign: int = -1,
        use_postprocessing: bool = True,
        post_min_peak_distance: int = 5,
        post_relative_peak_threshold: float = 0.4,
        post_region_threshold_factor: float = 0.5,
        post_min_component_size: int = 15,
        post_max_component_size: int = 150,
    ) -> None:
        self.S = S
        self.m_null = m_null
        self.log_sigma = log_sigma
        self.smooth_sigma = smooth_sigma
        self.normalize_per_pixel = normalize_per_pixel
        self.sign = sign
        self.use_postprocessing = use_postprocessing
        self.post_min_peak_distance = post_min_peak_distance
        self.post_relative_peak_threshold = post_relative_peak_threshold
        self.post_region_threshold_factor = post_region_threshold_factor
        self.post_min_component_size = post_min_component_size
        self.post_max_component_size = post_max_component_size
        self._simple_threshold: float = 0.5
        self._col_norm: np.ndarray | None = None
        if self.S is not None:
            self._update_col_norm()

    def _update_col_norm(self) -> None:
        col_sum = self.S.sum(axis=0)
        self._col_norm = np.where(col_sum > 1e-9, col_sum, 1.0)

    def _compute_raw_batch(self, M_batch: np.ndarray) -> np.ndarray:
        M_proc = preprocess_measurements(M_batch)
        delta = M_proc - self.m_null
        delta_vec = flatten_measurement(delta, symmetric=True)
        I_raw = self.sign * (delta_vec @ self.S)
        if self.normalize_per_pixel:
            I_raw = I_raw / self._col_norm[None, :]
        K = I_raw.shape[0]
        I_raw = I_raw.reshape(K, 64, 64)
        out = np.empty_like(I_raw)
        for k in range(K):
            I_log = -gaussian_laplace(I_raw[k], sigma=self.log_sigma)
            I_smooth = gaussian_filter(I_log, sigma=self.smooth_sigma)
            lo, hi = float(I_smooth.min()), float(I_smooth.max())
            out[k] = 0.0 if hi - lo < 1e-12 else (I_smooth - lo) / (hi - lo)
        return out

    def _segment_batch(self, raw_batch: np.ndarray) -> np.ndarray:
        if not self.use_postprocessing:
            thr = getattr(self, "_simple_threshold", 0.5)
            return (raw_batch > thr).astype(np.uint8)
        return segment_batch(
            raw_batch,
            min_peak_distance=self.post_min_peak_distance,
            relative_peak_threshold=self.post_relative_peak_threshold,
            region_threshold_factor=self.post_region_threshold_factor,
            min_component_size=self.post_min_component_size,
            max_component_size=self.post_max_component_size,
        )

    def fit(
        self,
        M_train: np.ndarray,  # noqa: N803
        I_train: np.ndarray,  # noqa: N803
        M_val: np.ndarray | None = None,  # noqa: N803
        I_val: np.ndarray | None = None,  # noqa: N803
    ) -> None:
        if self.S is None:
            self.S, _ = load_chosen_S()
            self._update_col_norm()
        if self.m_null is None:
            data0 = M_train[(I_train.sum(axis=(1, 2)) == 0)]
            if data0.shape[0] == 0:
                raise ValueError("Brak próbek Data0 — podaj m_null jawnie.")
            from ust_toolbox.preprocessing.null_measurement import (
                estimate_null_measurement,
            )
            self.m_null = estimate_null_measurement(preprocess_measurements(data0))

        if M_val is None or I_val is None:
            return

        # Tuning rdzenia: sign × log_sigma × smooth_sigma, kryterium IoU raw > 0.5.
        best_core = None
        initial_sign = self.sign
        for sign in (initial_sign, -initial_sign):
            for ls in DEFAULT_LOG_SIGMA_GRID:
                for ss in DEFAULT_SMOOTH_SIGMA_GRID:
                    self.sign = sign
                    self.log_sigma = ls
                    self.smooth_sigma = ss
                    raw = self._compute_raw_batch(M_val)
                    score = _iou(I_val, raw, threshold=0.5)
                    if best_core is None or score > best_core["iou"]:
                        best_core = {"iou": score, "sign": sign,
                                     "log_sigma": ls, "smooth_sigma": ss}
        self.sign = best_core["sign"]
        self.log_sigma = best_core["log_sigma"]
        self.smooth_sigma = best_core["smooth_sigma"]
        self._val_iou_raw = best_core["iou"]

        # Tuning postprocessingu: peak_thr × region_factor.
        if not self.use_postprocessing:
            self._val_iou = best_core["iou"]
            return

        raw_val = self._compute_raw_batch(M_val)
        # Tuning na sample-mean IoU TYLKO dla próbek z fantomami (≥1). Wykluczamy
        # klasę 0: IoU(empty, empty)=1.0 w naszej konwencji preferuje agresywne
        # filtry znoszące wszystkie wykrycia.
        n_phantoms_val = np.array([label_im(I_val[i]) for i in range(I_val.shape[0])])
        with_phantoms = n_phantoms_val >= 1
        if with_phantoms.sum() == 0:
            self._val_iou = self._val_iou_raw
            return
        I_val_pos = I_val[with_phantoms]
        raw_val_pos = raw_val[with_phantoms]

        best_post = None

        # Wariant A: adaptive_segment z gridem (peak_thr, region_factor).
        self.use_postprocessing = True
        for pt in DEFAULT_PEAK_THRESH_GRID:
            for rf in DEFAULT_REGION_FACTOR_GRID:
                self.post_relative_peak_threshold = pt
                self.post_region_threshold_factor = rf
                seg = self._segment_batch(raw_val_pos)
                score = _iou(I_val_pos, seg, threshold=0.5)
                if best_post is None or score > best_post["iou"]:
                    best_post = {
                        "iou": float(score), "mode": "adaptive",
                        "peak_thr": pt, "region_factor": rf, "thr": None,
                    }

        # Wariant B: prosty próg (raw > thr) — fallback.
        for thr in (0.3, 0.4, 0.5, 0.6):
            seg = (raw_val_pos > thr).astype(np.uint8)
            score = _iou(I_val_pos, seg, threshold=0.5)
            if score > best_post["iou"]:
                best_post = {
                    "iou": float(score), "mode": "threshold",
                    "peak_thr": None, "region_factor": None, "thr": thr,
                }

        if best_post["mode"] == "adaptive":
            self.use_postprocessing = True
            self.post_relative_peak_threshold = best_post["peak_thr"]
            self.post_region_threshold_factor = best_post["region_factor"]
        else:
            self.use_postprocessing = False
            self._simple_threshold = best_post["thr"]
        self._val_iou = best_post["iou"]
        self._post_mode = best_post["mode"]

    def predict(self, M: np.ndarray, mode: ReconstructionMode = "raw") -> np.ndarray:
        return self.predict_batch(M[None, ...], mode=mode)[0]

    def predict_batch(
        self, M_batch: np.ndarray, mode: ReconstructionMode = "raw"  # noqa: N803
    ) -> np.ndarray:
        if self.S is None or self.m_null is None:
            raise RuntimeError(
                "CURIReconstructor nie jest gotowy — wywołaj fit() lub podaj S, m_null."
            )
        raw = self._compute_raw_batch(M_batch)
        if mode == "raw":
            return raw
        if mode == "segmented":
            return self._segment_batch(raw)
        raise ValueError(f"mode must be 'raw' or 'segmented', got {mode!r}")

    def get_hyperparameters(self) -> dict:
        return {
            "log_sigma": self.log_sigma,
            "smooth_sigma": self.smooth_sigma,
            "normalize_per_pixel": self.normalize_per_pixel,
            "sign": self.sign,
            "use_postprocessing": self.use_postprocessing,
            "post_relative_peak_threshold": self.post_relative_peak_threshold,
            "post_region_threshold_factor": self.post_region_threshold_factor,
            "post_min_component_size": self.post_min_component_size,
            "post_max_component_size": self.post_max_component_size,
            "simple_threshold": getattr(self, "_simple_threshold", None),
            "post_mode": getattr(self, "_post_mode", None),
        }


def label_im(mask: np.ndarray) -> int:
    """Liczba komponentów (fantomów) w masce binarnej."""
    from scipy.ndimage import label
    _, n = label(mask > 0.5)
    return int(n)
