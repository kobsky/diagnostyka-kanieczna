"""Pętla benchmarkowa: porównanie rekonstruktorów na wspólnym zbiorze testowym."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ust_toolbox.evaluation.metrics import compute_all_metrics
from ust_toolbox.reconstructors.base import BaseReconstructor


def _eval_subset(
    name: str,
    rec: BaseReconstructor,
    M: np.ndarray,
    masks: np.ndarray,
    class_label: int | str,
    threshold: float,
) -> dict:
    """Ewaluacja jednego rekonstruktora na podzbiorze (cała klasa lub 'all')."""
    if M.shape[0] == 0:
        return {
            "method": name, "n_phantoms_class": class_label,
            "iou": float("nan"), "dice": float("nan"), "ssim": float("nan"),
            "mse": float("nan"), "phantom_error": float("nan"),
            "time_per_sample_ms": float("nan"), "n_samples": 0,
        }
    t0 = time.perf_counter()
    preds_raw = rec.predict_batch(M, mode="raw")
    preds_seg = rec.predict_batch(M, mode="segmented")
    elapsed = time.perf_counter() - t0
    metrics = compute_all_metrics(masks, preds_raw, preds_seg, threshold=threshold)
    return {
        "method": name,
        "n_phantoms_class": class_label,
        "iou": metrics["iou"],
        "dice": metrics["dice"],
        "ssim": metrics["ssim"],
        "mse": metrics["mse"],
        "phantom_error": metrics["phantom_error"]["mean_error_px"],
        "time_per_sample_ms": 1000.0 * elapsed / M.shape[0],
        "n_samples": int(M.shape[0]),
    }


def run_benchmark(
    reconstructors: dict[str, BaseReconstructor],
    measurements: np.ndarray,
    masks: np.ndarray,
    n_phantoms: np.ndarray,
    threshold: float = 0.5,
    per_class: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Wsadowa ewaluacja wielu rekonstruktorów na tym samym zbiorze testowym."""
    rows: list[dict] = []
    classes = sorted(np.unique(n_phantoms).tolist()) if per_class else []
    for name, rec in reconstructors.items():
        if verbose:
            print(f"Benchmark: {name}")
        # Agregacja "all".
        rows.append(_eval_subset(name, rec, measurements, masks, "all", threshold))
        if per_class:
            for c in classes:
                sel = n_phantoms == c
                rows.append(_eval_subset(
                    name, rec, measurements[sel], masks[sel], int(c), threshold,
                ))
    return pd.DataFrame(rows)


def save_benchmark_results(df: pd.DataFrame, path: Path | str) -> None:
    """Zapis CSV + ładnej tabelki Markdown obok."""
    path = Path(path)
    df.to_csv(path, index=False)
    md = benchmark_summary_table(df)
    path.with_suffix(".md").write_text(md, encoding="utf-8")


def benchmark_summary_table(df: pd.DataFrame) -> str:
    """Tabela Markdown z wynikami agregowanymi ('all') per metoda."""
    sub = df[df["n_phantoms_class"] == "all"]
    lines = [
        "| Metoda | IoU | Dice | SSIM | MSE | Czas/próbka [ms] | N |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in sub.iterrows():
        lines.append(
            f"| {r['method']} | {r['iou']:.4f} | {r['dice']:.4f} | "
            f"{r['ssim']:.4f} | {r['mse']:.4f} | {r['time_per_sample_ms']:.2f} | "
            f"{r['n_samples']} |"
        )
    return "\n".join(lines) + "\n"
