"""
Faza 4 — ablacje BWTR (TYLKO na walidacji, żeby zachować świeży test split).

A) Liczba współczynników DCT ∈ {1, 3, 6, 10, 15}
B) Rozmiar bloku ∈ {4, 8, 16}, n_coef = max(1, int(0.047·bs²)) by zachować stosunek
C) smooth_sigma ∈ {0, 0.5, 1.0, 1.5, 2.0}
D) symmetric ∈ {True (210 par), False (420 par)} — czy asymetria 2 ms niesie informację

Każda ablacja używa lambdy/sign/thresholdu BAZOWEGO BWTR (z phase4_summary.json),
tylko zmieniany jest jeden wymiar — to zachowuje uczciwość porównania.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.data.splits import stratified_split
from ust_toolbox.evaluation.metrics import compute_all_metrics
from ust_toolbox.physics.geometry import ProbeGeometry
from ust_toolbox.physics.sensitivity_matrix import (
    build_sensitivity_matrix,
    load_chosen_S,
)
from ust_toolbox.preprocessing.null_measurement import estimate_null_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.reconstructors.bwtr import BWTRReconstructor

OUT = ROOT / "experiments" / "ablations"
OUT.mkdir(exist_ok=True)


def _eval_on_val(rec: BWTRReconstructor, M_val, masks_val, n_phantoms_val) -> dict:
    raw = rec.predict_batch(M_val, mode="raw")
    seg = rec.predict_batch(M_val, mode="segmented")
    # Tylko klasy z fantomami (≥1) — klasa 0 daje trywialne IoU=1.
    sel = n_phantoms_val >= 1
    metrics_all = compute_all_metrics(masks_val[sel], raw[sel], seg[sel])
    return {
        "iou": metrics_all["iou"],
        "dice": metrics_all["dice"],
        "ssim": metrics_all["ssim"],
        "mse": metrics_all["mse"],
        "phantom_error": metrics_all["phantom_error"]["mean_error_px"],
    }


def _plot_ablation(df: pd.DataFrame, x_col: str, title: str, png_path: Path) -> None:
    metrics = ["iou", "dice", "phantom_error", "time_ms"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, m in zip(axes, metrics):
        ax.bar(df[x_col].astype(str), df[m])
        ax.set_xlabel(x_col)
        ax.set_ylabel(m)
        ax.set_title(m)
        ax.grid(True, alpha=0.3, axis="y")
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    fig.savefig(png_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("Laduje dataset...")
    ds = USTDataset(data_dir=ROOT / "data")
    n_ph = ds.n_phantoms
    tr, va, _te = stratified_split(n_ph, random_state=42)
    data0 = ds.measurements[tr][n_ph[tr] == 0]
    m_null = estimate_null_measurement(preprocess_measurements(data0))
    S, geometry = load_chosen_S(ROOT / "experiments" / "chosen_S_config.json")
    M_val = ds.measurements[va]
    masks_val = ds.masks[va]
    n_val = n_ph[va]

    # Bazowe hiperparametry z phase4_summary.json
    summary_path = ROOT / "experiments" / "phase4_summary.json"
    base = json.loads(summary_path.read_text(encoding="utf-8"))["bwtr_hyperparams"]
    BASE_LAMBDA = float(base["lambda_"])
    BASE_SIGN = int(base["sign"])
    BASE_THR = float(base["simple_threshold"])
    BASE_SMOOTH = float(base["smooth_sigma"])
    print(f"Bazowe: lambda={BASE_LAMBDA:.4g}, sign={BASE_SIGN}, "
          f"thr={BASE_THR}, smooth={BASE_SMOOTH}")

    # === Ablacja A: liczba współczynników DCT ===
    print("\n=== Ablacja A: n_coefficients ===")
    rows_a = []
    for n in (1, 3, 6, 10, 15):
        t0 = time.perf_counter()
        rec = BWTRReconstructor(
            S=S, m_null=m_null, block_size=8, n_coefficients=n,
            lambda_=BASE_LAMBDA, sign=BASE_SIGN,
            smooth_sigma=BASE_SMOOTH,
            use_postprocessing=False, simple_threshold=BASE_THR,
        )
        rec.fit(np.empty((0, 21, 21)), np.empty((0, 64, 64)))
        elapsed = (time.perf_counter() - t0) * 1000
        n_unk = 64 * n
        m = _eval_on_val(rec, M_val, masks_val, n_val)
        m.update({
            "n_coefficients": n, "n_unknowns": n_unk,
            "overdetermined": 210 >= n_unk, "time_ms": elapsed,
        })
        rows_a.append(m)
        print(f"  n={n:2d}  n_unk={n_unk:4d}  IoU={m['iou']:.4f}  "
              f"Dice={m['dice']:.4f}  phantom_err={m['phantom_error']:.2f}  "
              f"build+eval={elapsed:.0f}ms")
    df_a = pd.DataFrame(rows_a)
    df_a.to_csv(OUT / "ablation_n_coefficients.csv", index=False)
    _plot_ablation(df_a, "n_coefficients", "Ablacja A: liczba wspolczynnikow DCT",
                   OUT / "ablation_n_coefficients.png")

    # === Ablacja B: rozmiar bloku (stały ratio ≈ 3/64) ===
    print("\n=== Ablacja B: block_size ===")
    rows_b = []
    for bs in (4, 8, 16):
        if 64 % bs != 0:
            continue
        n_coef = max(1, int(round(0.047 * bs * bs)))  # ≈ 3/64 ratio
        t0 = time.perf_counter()
        rec = BWTRReconstructor(
            S=S, m_null=m_null, block_size=bs, n_coefficients=n_coef,
            lambda_=BASE_LAMBDA, sign=BASE_SIGN,
            smooth_sigma=BASE_SMOOTH,
            use_postprocessing=False, simple_threshold=BASE_THR,
        )
        rec.fit(np.empty((0, 21, 21)), np.empty((0, 64, 64)))
        elapsed = (time.perf_counter() - t0) * 1000
        n_blocks = (64 // bs) ** 2
        n_unk = n_blocks * n_coef
        m = _eval_on_val(rec, M_val, masks_val, n_val)
        m.update({
            "block_size": bs, "n_coefficients": n_coef, "n_unknowns": n_unk,
            "overdetermined": 210 >= n_unk, "time_ms": elapsed,
        })
        rows_b.append(m)
        print(f"  bs={bs:2d}  n_coef={n_coef:2d}  n_unk={n_unk:4d}  "
              f"IoU={m['iou']:.4f}  Dice={m['dice']:.4f}  "
              f"phantom_err={m['phantom_error']:.2f}")
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(OUT / "ablation_block_size.csv", index=False)
    _plot_ablation(df_b, "block_size", "Ablacja B: rozmiar bloku",
                   OUT / "ablation_block_size.png")

    # === Ablacja C: smooth_sigma ===
    print("\n=== Ablacja C: smooth_sigma ===")
    rows_c = []
    for sig in (0.0, 0.5, 1.0, 1.5, 2.0):
        t0 = time.perf_counter()
        rec = BWTRReconstructor(
            S=S, m_null=m_null, block_size=8, n_coefficients=3,
            lambda_=BASE_LAMBDA, sign=BASE_SIGN,
            smooth_sigma=sig,
            use_postprocessing=False, simple_threshold=BASE_THR,
        )
        rec.fit(np.empty((0, 21, 21)), np.empty((0, 64, 64)))
        elapsed = (time.perf_counter() - t0) * 1000
        m = _eval_on_val(rec, M_val, masks_val, n_val)
        m.update({"smooth_sigma": sig, "time_ms": elapsed})
        rows_c.append(m)
        print(f"  sigma={sig:.1f}  IoU={m['iou']:.4f}  Dice={m['dice']:.4f}  "
              f"phantom_err={m['phantom_error']:.2f}")
    df_c = pd.DataFrame(rows_c)
    df_c.to_csv(OUT / "ablation_smooth.csv", index=False)
    _plot_ablation(df_c, "smooth_sigma", "Ablacja C: wygladzanie koncowe",
                   OUT / "ablation_smooth.png")

    # === Ablacja D: symmetric (210) vs full (420) ===
    print("\n=== Ablacja D: symmetric vs full ===")
    rows_d = []
    # symmetric=True -> obecna S z load_chosen_S.
    # symmetric=False -> przebudowa S z tą samą geometrią/parametrami.
    for sym in (True, False):
        if sym:
            S_use = S
        else:
            S_use = build_sensitivity_matrix(
                geometry, width=2.0, smoothing_sigma=1.5,
                symmetric=False, endpoint_boost=0.0,
            )
        t0 = time.perf_counter()
        rec = BWTRReconstructor(
            S=S_use, m_null=m_null, block_size=8, n_coefficients=3,
            lambda_=BASE_LAMBDA, sign=BASE_SIGN,
            smooth_sigma=BASE_SMOOTH,
            symmetric=sym,
            use_postprocessing=False, simple_threshold=BASE_THR,
        )
        rec.fit(np.empty((0, 21, 21)), np.empty((0, 64, 64)))
        elapsed = (time.perf_counter() - t0) * 1000
        m = _eval_on_val(rec, M_val, masks_val, n_val)
        m.update({
            "symmetric": sym, "n_measurements": S_use.shape[0],
            "time_ms": elapsed,
        })
        rows_d.append(m)
        print(f"  symmetric={sym}  n_meas={S_use.shape[0]}  "
              f"IoU={m['iou']:.4f}  Dice={m['dice']:.4f}  "
              f"phantom_err={m['phantom_error']:.2f}")
    df_d = pd.DataFrame(rows_d)
    df_d.to_csv(OUT / "ablation_symmetric.csv", index=False)
    _plot_ablation(df_d, "symmetric", "Ablacja D: 210 vs 420 pomiarow",
                   OUT / "ablation_symmetric.png")

    print(f"\nZapisano ablacje do: {OUT}")


if __name__ == "__main__":
    main()
