"""Rekonstruktor Tikhonowa bezpośredni (closed-form, SVD-based)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from ust_toolbox.evaluation.metrics import iou as _iou
from ust_toolbox.physics.sensitivity_matrix import load_chosen_S
from ust_toolbox.preprocessing.delta import flatten_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.reconstructors.base import BaseReconstructor, ReconstructionMode


class TikhonovReconstructor(BaseReconstructor):
    """
    Tikhonow: I = (S^T S + λI)^-1 S^T Δm.

    Rozwiązanie SVD-based — tańsze pamięciowo niż jawne S^T S (4096×4096):
        S = U·Σ·V^T  →  K = V · diag(σ/(σ²+λ)) · U^T  (kształt 4096×210)

    Dobór λ: wymagany docelowy współczynnik uwarunkowania
    C(λ) = (σ_max² + λ)/(σ_min² + λ) = target_cond, rozwiązany analitycznie:
        λ = (σ_max² - target_cond·σ_min²) / (target_cond - 1)

    Uwaga o `sign`: sign=-1 hardcoded; nie jest tunowany empirycznie (w odróżnieniu
    od CURI/BWTR, gdzie sign jest wyznaczany z siatki {-1, +1} w fit()). Tikhonow
    bezpośredni pełni rolę negative result — brak tunowania znaku jest celowy.
    """

    def __init__(
        self,
        S: np.ndarray | None = None,
        m_null: np.ndarray | None = None,
        lambda_: float | None = None,
        target_cond: float = 100.0,
        sign: int = -1,
        smooth_sigma: float = 0.5,
    ) -> None:
        self.S = S
        self.m_null = m_null
        self.lambda_ = lambda_
        self.target_cond = target_cond
        self.sign = sign
        self.smooth_sigma = smooth_sigma
        # SVD i K cache.
        self._U: np.ndarray | None = None
        self._sigma: np.ndarray | None = None
        self._Vt: np.ndarray | None = None
        self._K: np.ndarray | None = None
        self._val_iou: float | None = None
        if self.S is not None:
            self._compute_svd()
            if self.lambda_ is not None:
                self._rebuild_K()

    def _compute_svd(self) -> None:
        U, sigma, Vt = np.linalg.svd(self.S, full_matrices=False)
        self._U, self._sigma, self._Vt = U, sigma, Vt

    def _lambda_from_cond(self, target_cond: float) -> float:
        smax2 = float(self._sigma[0] ** 2)
        smin2 = float(self._sigma[-1] ** 2)
        denom = target_cond - 1.0
        lam = (smax2 - target_cond * smin2) / denom if denom > 0 else smax2
        if lam <= 0:
            # Problem dobrze uwarunkowany — i tak chcemy małą regularyzację.
            lam = 1e-6 * smax2
        return float(lam)

    def _rebuild_K(self) -> None:
        sigma = self._sigma
        d = sigma / (sigma ** 2 + self.lambda_)
        self._K = self._Vt.T @ np.diag(d) @ self._U.T  # (4096, 210)

    def fit(
        self,
        M_train: np.ndarray,  # noqa: N803
        I_train: np.ndarray,  # noqa: N803
        M_val: np.ndarray | None = None,  # noqa: N803
        I_val: np.ndarray | None = None,  # noqa: N803
    ) -> None:
        if self.S is None:
            self.S, _ = load_chosen_S()
            self._compute_svd()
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

        # Dotuningowanie λ na walidacji (10 wartości log wokół wyznaczonej).
        if M_val is not None and I_val is not None:
            base = float(self.lambda_)
            lam_grid = np.geomspace(base * 1e-3, base * 1e3, 10)
            best = None
            for lam in lam_grid:
                self.lambda_ = float(lam)
                self._rebuild_K()
                preds = self.predict_batch(M_val)
                score = _iou(I_val, preds, threshold=0.5)
                if best is None or score > best[0]:
                    best = (score, float(lam))
            self.lambda_ = best[1]
            self._rebuild_K()
            self._val_iou = best[0]

    def predict(self, M: np.ndarray, mode: ReconstructionMode = "raw") -> np.ndarray:
        return self.predict_batch(M[None, ...], mode=mode)[0]

    def predict_batch(
        self, M_batch: np.ndarray, mode: ReconstructionMode = "raw"  # noqa: N803
    ) -> np.ndarray:
        if self.S is None or self.m_null is None or self._K is None:
            raise RuntimeError(
                "TikhonovReconstructor nie jest gotowy — wywołaj fit() albo podaj S, m_null + lambda_."
            )
        M_proc = preprocess_measurements(M_batch)
        delta = M_proc - self.m_null
        delta_vec = flatten_measurement(delta, symmetric=True)  # (K, 210)
        I_raw = self.sign * (delta_vec @ self._K.T)  # (K, 4096)
        K = I_raw.shape[0]
        I_raw = I_raw.reshape(K, 64, 64)
        out = np.empty_like(I_raw)
        for k in range(K):
            img = gaussian_filter(I_raw[k], sigma=self.smooth_sigma)
            lo, hi = float(img.min()), float(img.max())
            if hi - lo < 1e-12:
                out[k] = 0.0
            else:
                out[k] = (img - lo) / (hi - lo)
        if mode == "raw":
            return out
        if mode == "segmented":
            # Tikhonow celowo bez postprocessingu adaptywnego — pokazujemy
            # że problem jest w rdzeniu rekonstrukcji, nie w segmentacji.
            return (out > 0.5).astype(np.uint8)
        raise ValueError(f"mode must be 'raw' or 'segmented', got {mode!r}")

    def get_hyperparameters(self) -> dict:
        return {
            "lambda_": float(self.lambda_) if self.lambda_ is not None else None,
            "target_cond": self.target_cond,
            "sigma_max": float(self._sigma[0]) if self._sigma is not None else None,
            "sigma_min": float(self._sigma[-1]) if self._sigma is not None else None,
            "smooth_sigma": self.smooth_sigma,
            "sign": self.sign,
            "val_iou": self._val_iou,
        }

    def plot_lambda_curve(self, path: str | Path) -> None:
        """Krzywa C(λ) na wykresie log-log, z zaznaczoną wybraną λ."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if self._sigma is None:
            raise RuntimeError("Brak SVD — wywołaj fit() lub przekaż S w __init__.")
        smax2 = self._sigma[0] ** 2
        smin2 = self._sigma[-1] ** 2
        lam_grid = np.geomspace(1e-6 * smax2, 1e2 * smax2, 200)
        cond = (smax2 + lam_grid) / (smin2 + lam_grid)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.loglog(lam_grid, cond, label="C(λ)")
        if self.lambda_ is not None:
            cstar = (smax2 + self.lambda_) / (smin2 + self.lambda_)
            ax.axvline(self.lambda_, color="red", linestyle="--",
                        label=f"λ* = {self.lambda_:.3g}, C={cstar:.1f}")
        ax.axhline(self.target_cond, color="gray", linestyle=":",
                    label=f"target_cond={self.target_cond}")
        ax.set_xlabel("λ")
        ax.set_ylabel("C(λ) = (σ_max² + λ)/(σ_min² + λ)")
        ax.set_title("Tikhonow: krzywa współczynnika uwarunkowania")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
