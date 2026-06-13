"""
Ablacje hiperparametrów MLP — wszystko na walidacji, test nietknięty.

Cztery ablacje (jedna zmienna naraz, reszta = konfiguracja bazowa):
    1. learning rate     {1e-2, 1e-3, 3e-4, 1e-4}
    2. dropout           {0.0, 0.2, 0.3, 0.5}
    3. architektura      [512,1024,2048,1024] vs [256,512,512] vs [512,1024]
    4. pos_weight        {1, 25, 49.22 (z gęstości wtrąceń), 100}

Konfiguracja bazowa (lr=1e-3, dropout=0.3, hidden=[512,1024,2048,1024],
pos_weight z gęstości) trenowana RAZ i współdzielona między ablacjami.

Każdy wiersz: metryki val (all + tylko próbki z wtrąceniami + per klasa —
kontrola, czy mniejszy model nie regresuje na najtrudniejszej klasie 3),
strata train/val w najlepszej epoce i ich stosunek (miara przeuczenia),
liczba parametrów, epoki, czas.

Dodatkowo: krzywa IoU vs próg segmentacji dla modelu z cache
(uzasadnienie wyboru progu).

Wyniki: experiments/neural/ablation_mlp_{lr,dropout,architecture,pos_weight}.csv
        + ablation_mlp_threshold_curve.{csv,png}
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.data.splits import stratified_split
from ust_toolbox.evaluation.metrics import dice, iou, iou_per_sample, mse
from ust_toolbox.reconstructors.neural import MLPReconstructor, count_parameters

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42

BASE_CONFIG: dict = {
    "hidden": (512, 1024, 2048, 1024),
    "dropout": 0.3,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "batch_size": 64,
    "max_epochs": 150,
    "patience": 20,
    "pos_weight": None,  # None → policzony z gęstości wtrąceń na train (49.22)
    "random_state": RANDOM_STATE,
}

ABLATIONS: dict[str, list] = {
    "lr": [1e-2, 1e-3, 3e-4, 1e-4],
    "dropout": [0.0, 0.2, 0.3, 0.5],
    "hidden": [(512, 1024, 2048, 1024), (256, 512, 512), (512, 1024)],
    "pos_weight": [1.0, 25.0, None, 100.0],  # None = auto z gęstości (baza)
}

# Wartość bazowa per parametr — ten wiersz jest współdzielony (trening raz).
BASE_VALUES: dict = {
    "lr": 1e-3,
    "dropout": 0.3,
    "hidden": (512, 1024, 2048, 1024),
    "pos_weight": None,
}


def evaluate_model(rec: MLPReconstructor, M_val, I_val, n_phantoms_val) -> dict:  # noqa: N803
    """Metryki walidacyjne: all, tylko z wtrąceniami, per klasa fantomów."""
    raw = rec.predict_batch(M_val, mode="raw")
    seg = rec.predict_batch(M_val, mode="segmented").astype(np.float64)
    with_ph = I_val.sum(axis=(1, 2)) > 0

    hist = rec.history_
    best = hist["best_epoch"]
    train_at_best = hist["train_loss"][best]
    val_at_best = hist["best_val_loss"]

    out = {
        "iou_all": iou(I_val, seg),
        "iou_positives": iou(I_val[with_ph], seg[with_ph]),
        "dice_all": dice(I_val, seg),
        "mse_all": mse(I_val, raw),
        "train_loss_best": train_at_best,
        "val_loss_best": val_at_best,
        "overfit_ratio": val_at_best / train_at_best if train_at_best > 0 else float("nan"),
        "threshold": rec.threshold,
        "pos_weight_effective": rec.pos_weight,
        "n_parameters": count_parameters(rec.model),
        "epochs_run": hist["epochs_run"],
        "best_epoch": best,
        "train_time_s": hist["train_time_s"],
    }
    for c in (0, 1, 2, 3):
        sel = n_phantoms_val == c
        out[f"iou_class{c}"] = iou(I_val[sel], seg[sel]) if sel.any() else float("nan")
    return out


def main() -> None:
    dataset = USTDataset(data_dir=ROOT / "data")
    train_idx, val_idx, _ = stratified_split(dataset.n_phantoms, random_state=RANDOM_STATE)
    M_train, I_train = dataset.measurements[train_idx], dataset.masks[train_idx]
    M_val, I_val = dataset.measurements[val_idx], dataset.masks[val_idx]
    n_phantoms_val = dataset.n_phantoms[val_idx]

    cache: dict[str, dict] = {}  # klucz konfiguracji → wynik (baza liczona raz)

    def run_config(**overrides) -> dict:
        cfg = {**BASE_CONFIG, **overrides}
        key = json.dumps(
            {k: list(v) if isinstance(v, tuple) else v for k, v in sorted(cfg.items())}
        )
        if key in cache:
            return cache[key]
        rec = MLPReconstructor(**cfg)
        t0 = time.perf_counter()
        rec.fit(M_train, I_train, M_val, I_val)
        elapsed = time.perf_counter() - t0
        result = evaluate_model(rec, M_val, I_val, n_phantoms_val)
        result["wall_time_s"] = elapsed
        cache[key] = result
        return result

    for param, values in ABLATIONS.items():
        print(f"=== Ablacja: {param} ===")
        rows = []
        for v in values:
            label = "auto(49.22)" if (param == "pos_weight" and v is None) else str(list(v) if isinstance(v, tuple) else v)
            print(f"  {param} = {label} ...")
            res = run_config(**{param: v})
            rows.append({param: label, "is_base": v == BASE_VALUES[param], **res})
            print(
                f"    IoU(all)={res['iou_all']:.4f}  IoU(poz)={res['iou_positives']:.4f}  "
                f"IoU(kl.3)={res['iou_class3']:.4f}  rozjazd={res['overfit_ratio']:.2f}  "
                f"epoki={res['epochs_run']}  czas={res['train_time_s']:.0f}s"
            )
        name = "architecture" if param == "hidden" else param
        pd.DataFrame(rows).to_csv(OUT_DIR / f"ablation_mlp_{name}.csv", index=False)

    # ------------------------------------------------------------------ #
    # Krzywa IoU vs próg segmentacji — model z cache (konfiguracja bieżąca).
    # ------------------------------------------------------------------ #
    print("Krzywa IoU vs próg segmentacji (model z cache)...")
    rec = MLPReconstructor.load(OUT_DIR / "mlp_baseline.pt")
    with_ph = I_val.sum(axis=(1, 2)) > 0
    raw_pos = rec.predict_batch(M_val[with_ph], mode="raw")
    I_pos = I_val[with_ph]
    thresholds = np.arange(0.05, 0.96, 0.05)
    curve = [
        {
            "threshold": float(t),
            "iou_positives": float(iou_per_sample(I_pos, (raw_pos > t).astype(np.float64)).mean()),
        }
        for t in thresholds
    ]
    df_curve = pd.DataFrame(curve)
    df_curve.to_csv(OUT_DIR / "ablation_mlp_threshold_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df_curve["threshold"], df_curve["iou_positives"], "o-")
    best_row = df_curve.loc[df_curve["iou_positives"].idxmax()]
    ax.axvline(best_row["threshold"], color="tab:red", ls="--",
               label=f"optimum: próg={best_row['threshold']:.2f}, IoU={best_row['iou_positives']:.3f}")
    ax.set_xlabel("Próg segmentacji")
    ax.set_ylabel("IoU (próbki z wtrąceniami, walidacja)")
    ax.set_title("Dobór progu segmentacji MLP na walidacji")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_mlp_threshold_curve.png", dpi=120)
    plt.close(fig)
    print("Gotowe.")


if __name__ == "__main__":
    main()
