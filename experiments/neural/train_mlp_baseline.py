"""
Początkowy trening MLP (konfiguracja startowa) i ewaluacja na walidacji.

Trenuje MLP w konfiguracji startowej (przed strojeniem) — punkt wyjścia dla
ablacji hiperparametrów (`ablation_mlp.py`), które wyłaniają model finalny
(`select_final_mlp.py`, cache `mlp_final.pt`). Zbiór testowy NIE jest tu
dotykany (finalny benchmark robi to raz, osobno).

Cache (ładowany, jeśli istnieje — chyba że FORCE_RETRAIN_NEURAL=1 albo --force):
    experiments/neural/mlp_baseline.pt            — wagi + normalizer + m_NULL + próg
    experiments/neural/mlp_baseline_history.json  — przebieg treningu
    experiments/neural/mlp_baseline_val_metrics.json — metryki walidacyjne
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.data.splits import stratified_split
from ust_toolbox.evaluation.metrics import (
    compute_all_metrics,
    icc_pearson,
    iou,
    rie,
)
from ust_toolbox.reconstructors.neural import MLPReconstructor, count_parameters

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CACHE_DIR = Path(__file__).resolve().parent
MODEL_PATH = CACHE_DIR / "mlp_baseline.pt"
HISTORY_PATH = CACHE_DIR / "mlp_baseline_history.json"
METRICS_PATH = CACHE_DIR / "mlp_baseline_val_metrics.json"

RANDOM_STATE = 42


def evaluate_on_split(
    rec: MLPReconstructor, M: np.ndarray, I: np.ndarray  # noqa: N803
) -> dict:
    """Komplet metryk (IoU/Dice/SSIM/MSE/phantom_error + ICC/RIE) na zbiorze."""
    raw = rec.predict_batch(M, mode="raw")
    seg = rec.predict_batch(M, mode="segmented")
    metrics = compute_all_metrics(I, raw, seg)
    metrics["icc"] = icc_pearson(I, raw)
    metrics["rie"] = rie(I, raw)

    # Dodatkowo IoU tylko na próbkach z wtrąceniami — pełny zbiór zawiera
    # ~8% pustych próbek Data0 liczonych jako IoU=1, co zawyża średnią.
    with_phantoms = I.sum(axis=(1, 2)) > 0
    metrics["iou_positives_only"] = iou(I[with_phantoms], seg[with_phantoms])
    return metrics


def main() -> dict:
    force = "--force" in sys.argv or os.environ.get("FORCE_RETRAIN_NEURAL") == "1"

    dataset = USTDataset(data_dir=DATA_DIR)
    train_idx, val_idx, _test_idx = stratified_split(
        dataset.n_phantoms, random_state=RANDOM_STATE
    )
    M_train, I_train = dataset.measurements[train_idx], dataset.masks[train_idx]
    M_val, I_val = dataset.measurements[val_idx], dataset.masks[val_idx]

    if MODEL_PATH.exists() and not force:
        print(f"Cache znaleziony — ładuję {MODEL_PATH.name} (FORCE_RETRAIN_NEURAL=1 wymusza retrening).")
        rec = MLPReconstructor.load(MODEL_PATH)
        train_time = rec.history_.get("train_time_s") if rec.history_ else None
    else:
        rec = MLPReconstructor(random_state=RANDOM_STATE)
        print("Trening MLP (max 150 epok, early stopping patience=20)...")
        t0 = time.perf_counter()
        rec.fit(M_train, I_train, M_val, I_val)
        train_time = time.perf_counter() - t0
        rec.save(MODEL_PATH)
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(rec.history_, f, indent=2)

    # Statystyki niezbalansowania pikseli (uzasadnienie pos_weight).
    n_pos = float(I_train.sum())
    n_total = float(I_train.size)
    pixel_stats = {
        "n_pixels_train": int(n_total),
        "n_inclusion_pixels_train": int(n_pos),
        "inclusion_density": n_pos / n_total,
        "background_to_inclusion_ratio": (n_total - n_pos) / n_pos,
    }

    print("Ewaluacja na walidacji (641 próbek)...")
    val_metrics = evaluate_on_split(rec, M_val, I_val)

    summary = {
        "hyperparameters": rec.get_hyperparameters(),
        "n_parameters": count_parameters(rec.model),
        "pixel_stats_train": pixel_stats,
        "split_sizes": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(_test_idx)),
        },
        "training": {
            "epochs_run": rec.history_["epochs_run"],
            "best_epoch": rec.history_["best_epoch"],
            "final_train_loss": rec.history_["train_loss"][-1],
            "best_val_loss": rec.history_["best_val_loss"],
            "train_loss_at_best_epoch": rec.history_["train_loss"][rec.history_["best_epoch"]],
            "train_time_s": train_time,
        },
        "val_metrics": val_metrics,
        "cache_size_mb": MODEL_PATH.stat().st_size / 1e6,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    print(json.dumps(summary, indent=2, default=float))
    return summary


if __name__ == "__main__":
    main()
