"""
BWTR (Block-Wise Transform + Regularization) — Wykład 3.

Idea: zamiast szukać 4096 pikseli z 210 pomiarów (silnie niedookreślone),
parametryzujemy obraz przez 192 współczynniki DCT blokowe (dla bs=8, n=3).
Wówczas problem `Δm = J_DCT · b` jest NADOKREŚLONY (210 > 192), regularyzacja
Tikhonowa działa zgodnie z teorią (`C(λ)` ma sens).

Pipeline `predict_batch`:
    1. ΔM = preprocess(M) - m_null
    2. Δm_vec = flatten_measurement (210 albo 420)
    3. b = K · Δm_vec   gdzie K = (J^T J + λI)^-1 J^T  (SVD-based)
    4. I_flat = D_inv · b
    5. I = reshape, sign-shift, optional Gauss
    6. Normalizacja [0,1], mode='segmented' → próg lub adaptive_segment.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, label

from ust_toolbox.evaluation.metrics import iou as _iou
from ust_toolbox.physics.sensitivity_matrix import load_chosen_S
from ust_toolbox.postprocessing.segmentation import segment_batch
from ust_toolbox.preprocessing.delta import flatten_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.reconstructors.base import BaseReconstructor, ReconstructionMode
from ust_toolbox.reconstructors.bwtr_dct import build_decompression_matrix


class BWTRReconstructor(BaseReconstructor):
    """
    Rekonstruktor BWTR.

    Parametry "metody" (block_size, n_coefficients) NIE są tunowane w `fit()`
    — te idą do ablacji w `phase4_ablations.py` (są przedmiotem badania).
    Tunowane: `lambda_`, `sign`, `simple_threshold`, opcjonalnie wybór trybu post.

    Uwaga o `sign`: efektywny znak rekonstrukcji zależy od złożenia kilku
    konwencji (kierunek Δm = M − m_NULL, normalizacja per-piksel, konwencja
    znaku w postprocessingu), dlatego nie jest zakładany a priori, lecz
    wyznaczany empirycznie na walidacji z siatki {-1, +1}.
    """

    def __init__(
        self,
        S: np.ndarray | None = None,
        m_null: np.ndarray | None = None,
        block_size: int = 8,
        n_coefficients: int = 3,
        lambda_: float | None = None,
        target_cond: float = 100.0,
        sign: int = -1,
        smooth_sigma: float = 1.0,
        symmetric: bool = True,
        use_postprocessing: bool = True,
        simple_threshold: float = 0.4,
        post_min_peak_distance: int = 5,
        post_relative_peak_threshold: float = 0.4,
        post_region_threshold_factor: float = 0.5,
        post_min_component_size: int = 15,
        post_max_component_size: int = 150,
    ) -> None:
        self.S = S
        self.m_null = m_null
        self.block_size = block_size
        self.n_coefficients = n_coefficients
        self.lambda_ = lambda_
        self.target_cond = target_cond
        self.sign = sign
        self.smooth_sigma = smooth_sigma
        self.symmetric = symmetric
        self.use_postprocessing = use_postprocessing
        self.simple_threshold = simple_threshold
        self.post_min_peak_distance = post_min_peak_distance
        self.post_relative_peak_threshold = post_relative_peak_threshold
        self.post_region_threshold_factor = post_region_threshold_factor
        self.post_min_component_size = post_min_component_size
        self.post_max_component_size = post_max_component_size

        # Cache.
        self._D_inv: np.ndarray | None = None  # (4096, n_unknowns)
        self._J_DCT: np.ndarray | None = None  # (n_meas, n_unknowns)
        self._U: np.ndarray | None = None
        self._sigma: np.ndarray | None = None
        self._Vt: np.ndarray | None = None
        self._reconstruction_matrix: np.ndarray | None = None  # D_inv @ K, (4096, n_meas)
        self._val_iou: float | None = None

        if self.S is not None:
            self._build_dct_basis()
            self._compute_J_svd()
            if self.lambda_ is not None:
                self._rebuild_K()

    def _build_dct_basis(self) -> None:
        self._D_inv = build_decompression_matrix(
            image_shape=(64, 64),
            block_size=self.block_size,
            n_coefficients=self.n_coefficients,
        )  # (4096, n_unknowns)

    def _compute_J_svd(self) -> None:
        self._J_DCT = self.S @ self._D_inv  # (n_meas, n_unknowns)
        U, sigma, Vt = np.linalg.svd(self._J_DCT, full_matrices=False)
        self._U, self._sigma, self._Vt = U, sigma, Vt

    def _lambda_from_cond(self, target_cond: float) -> float:
        smax2 = float(self._sigma[0] ** 2)
        smin2 = float(self._sigma[-1] ** 2)
        denom = target_cond - 1.0
        lam = (smax2 - target_cond * smin2) / denom if denom > 0 else smax2
        if lam <= 0:
            lam = 1e-6 * smax2
        return float(lam)

    def _rebuild_K(self) -> None:
        sigma = self._sigma
        d = sigma / (sigma ** 2 + self.lambda_)
        K = self._Vt.T @ np.diag(d) @ self._U.T  # (n_unknowns, n_meas)
        # Prekompozycja D_inv @ K: rekonstrukcja jednym mnożeniem zamiast dwóch (wydajność predict_batch).
        self._reconstruction_matrix = self._D_inv @ K  # (4096, n_meas)

    def fit(
        self,
        M_train: np.ndarray,  # noqa: N803
        I_train: np.ndarray,  # noqa: N803
        M_val: np.ndarray | None = None,  # noqa: N803
        I_val: np.ndarray | None = None,  # noqa: N803
    ) -> None:
        if self.S is None:
            self.S, _ = load_chosen_S()
        if self._D_inv is None:
            self._build_dct_basis()
        if self._sigma is None:
            self._compute_J_svd()
        if self.m_null is None:
            data0 = M_train[(I_train.sum(axis=(1, 2)) == 0)]
            if data0.shape[0] == 0:
                raise ValueError("Brak próbek Data0 — podaj m_null jawnie.")
            from ust_toolbox.preprocessing.null_measurement import (
                estimate_null_measurement,
            )
            self.m_null = estimate_null_measurement(preprocess_measurements(data0))

        if self.lambda_ is None:
            self.lambda_ = self._lambda_from_cond(self.target_cond)
        self._rebuild_K()

        if M_val is None or I_val is None:
            return

        # Tuning: lambda × simple_threshold × use_postprocessing (True/False).
        n_phantoms_val = np.array([_count_components(I_val[i]) for i in range(I_val.shape[0])])
        with_phantoms = n_phantoms_val >= 1
        if with_phantoms.sum() == 0:
            return
        I_val_pos = I_val[with_phantoms]

        base_lambda = float(self.lambda_)
        lam_grid = np.geomspace(base_lambda * 1e-2, base_lambda * 1e2, 7)
        thr_grid = (0.3, 0.4, 0.5)
        sign_grid = (-1, 1)

        best = None
        initial_sign = self.sign
        for lam in lam_grid:
            self.lambda_ = float(lam)
            self._rebuild_K()
            for sgn in sign_grid:
                self.sign = sgn
                raw_val_pos = self._compute_raw_batch(M_val)[with_phantoms]
                # A) prosty próg
                for thr in thr_grid:
                    seg = (raw_val_pos > thr).astype(np.uint8)
                    score = _iou(I_val_pos, seg)
                    if best is None or score > best["iou"]:
                        best = {
                            "iou": float(score), "lam": float(lam),
                            "sign": int(sgn),
                            "mode": "threshold", "thr": float(thr),
                        }
                # B) adaptive_segment
                self.use_postprocessing = True
                seg_adapt = segment_batch(
                    raw_val_pos,
                    min_peak_distance=self.post_min_peak_distance,
                    relative_peak_threshold=self.post_relative_peak_threshold,
                    region_threshold_factor=self.post_region_threshold_factor,
                    min_component_size=self.post_min_component_size,
                    max_component_size=self.post_max_component_size,
                )
                score_a = _iou(I_val_pos, seg_adapt)
                if score_a > best["iou"]:
                    best = {
                        "iou": float(score_a), "lam": float(lam),
                        "sign": int(sgn),
                        "mode": "adaptive", "thr": None,
                    }
                self.use_postprocessing = False
        # restore original sign jako default fallback (zostanie nadpisany dalej)
        self.sign = initial_sign

        self.lambda_ = best["lam"]
        self.sign = best["sign"]
        self._rebuild_K()
        if best["mode"] == "threshold":
            self.use_postprocessing = False
            self.simple_threshold = best["thr"]
        else:
            self.use_postprocessing = True
        self._val_iou = best["iou"]
        self._post_mode = best["mode"]

    def _compute_raw_batch(self, M_batch: np.ndarray) -> np.ndarray:
        M_proc = preprocess_measurements(M_batch)
        delta = M_proc - self.m_null
        delta_vec = flatten_measurement(delta, symmetric=self.symmetric)  # (K, n_meas)
        I_flat = self.sign * (delta_vec @ self._reconstruction_matrix.T)  # (K, 4096)
        K = I_flat.shape[0]
        I_flat = I_flat.reshape(K, 64, 64)
        out = np.empty_like(I_flat)
        for k in range(K):
            img = (
                gaussian_filter(I_flat[k], sigma=self.smooth_sigma)
                if self.smooth_sigma > 0
                else I_flat[k]
            )
            lo, hi = float(img.min()), float(img.max())
            out[k] = 0.0 if hi - lo < 1e-12 else (img - lo) / (hi - lo)
        return out

    def _segment_batch(self, raw_batch: np.ndarray) -> np.ndarray:
        if not self.use_postprocessing:
            return (raw_batch > self.simple_threshold).astype(np.uint8)
        return segment_batch(
            raw_batch,
            min_peak_distance=self.post_min_peak_distance,
            relative_peak_threshold=self.post_relative_peak_threshold,
            region_threshold_factor=self.post_region_threshold_factor,
            min_component_size=self.post_min_component_size,
            max_component_size=self.post_max_component_size,
        )

    def predict(self, M: np.ndarray, mode: ReconstructionMode = "raw") -> np.ndarray:
        return self.predict_batch(M[None, ...], mode=mode)[0]

    def predict_batch(
        self, M_batch: np.ndarray, mode: ReconstructionMode = "raw"  # noqa: N803
    ) -> np.ndarray:
        if (
            self.S is None or self.m_null is None
            or self._reconstruction_matrix is None
        ):
            raise RuntimeError("BWTRReconstructor nie jest gotowy — wywołaj fit().")
        raw = self._compute_raw_batch(M_batch)
        if mode == "raw":
            return raw
        if mode == "segmented":
            return self._segment_batch(raw)
        raise ValueError(f"mode must be 'raw' or 'segmented', got {mode!r}")

    def get_hyperparameters(self) -> dict:
        n_meas = self._J_DCT.shape[0] if self._J_DCT is not None else None
        n_unk = self._J_DCT.shape[1] if self._J_DCT is not None else None
        cond = None
        if self._sigma is not None and self.lambda_ is not None:
            smax2 = self._sigma[0] ** 2
            smin2 = self._sigma[-1] ** 2
            cond = float((smax2 + self.lambda_) / (smin2 + self.lambda_))
        return {
            "block_size": self.block_size,
            "n_coefficients": self.n_coefficients,
            "lambda_": float(self.lambda_) if self.lambda_ is not None else None,
            "target_cond": self.target_cond,
            "sign": self.sign,
            "smooth_sigma": self.smooth_sigma,
            "symmetric": self.symmetric,
            "n_measurements": n_meas,
            "n_unknowns": n_unk,
            "overdetermined": (n_meas is not None and n_unk is not None and n_meas >= n_unk),
            "cond_J_with_lambda": cond,
            "use_postprocessing": self.use_postprocessing,
            "simple_threshold": self.simple_threshold,
            "post_mode": getattr(self, "_post_mode", None),
        }


def _count_components(mask: np.ndarray) -> int:
    _, n = label(mask > 0.5)
    return int(n)
