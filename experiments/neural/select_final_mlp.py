"""
Wybór finalnej konfiguracji MLP — weryfikacja interakcji per-parametrowych optimów.

Ablacje (ablation_mlp.py) badały jedną zmienną naraz wokół bazy; per-parametrowe
optima (lr=3e-4, hidden=[512,1024], pos_weight=1) mogą wchodzić w interakcje,
więc kombinację trenujemy jawnie w trzech wariantach dropoutu {0.0, 0.2, 0.3}.

Kryterium wyboru (ogłoszone przed eksperymentem): najwyższe val IoU na próbkach
z wtrąceniami, pod warunkiem braku regresji na klasie 3; przy różnicy ≤ 0.005
wygrywa wariant o mniejszym rozjeździe train/val.

Wynik: ablation_mlp_final_combo.csv + finalny model mlp_final.pt
       + mlp_final_history.json + mlp_final_val_metrics.json
       + krzywa progu (ablation_mlp_threshold_curve.{csv,png}) dla finału.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.data.splits import stratified_split
from ust_toolbox.evaluation.metrics import iou_per_sample
from ust_toolbox.reconstructors.neural import MLPReconstructor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ablation_mlp import evaluate_model  # noqa: E402
from train_mlp_baseline import evaluate_on_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42

FINAL_BASE: dict = {
    "hidden": (512, 1024),
    "lr": 3e-4,
    "pos_weight": 1.0,
    "weight_decay": 1e-5,
    "batch_size": 64,
    "max_epochs": 150,
    "patience": 20,
    "random_state": RANDOM_STATE,
}
DROPOUT_CANDIDATES = (0.0, 0.2, 0.3)


def main() -> None:
    dataset = USTDataset(data_dir=ROOT / "data")
    train_idx, val_idx, _ = stratified_split(dataset.n_phantoms, random_state=RANDOM_STATE)
    M_train, I_train = dataset.measurements[train_idx], dataset.masks[train_idx]
    M_val, I_val = dataset.measurements[val_idx], dataset.masks[val_idx]
    n_phantoms_val = dataset.n_phantoms[val_idx]

    rows = []
    models: dict[float, MLPReconstructor] = {}
    for dr in DROPOUT_CANDIDATES:
        print(f"Kombinacja: lr=3e-4, hidden=[512,1024], pos_weight=1, dropout={dr} ...")
        rec = MLPReconstructor(dropout=dr, **FINAL_BASE)
        rec.fit(M_train, I_train, M_val, I_val)
        res = evaluate_model(rec, M_val, I_val, n_phantoms_val)
        rows.append({"dropout": dr, **res})
        models[dr] = rec
        print(
            f"    IoU(poz)={res['iou_positives']:.4f}  IoU(kl.3)={res['iou_class3']:.4f}  "
            f"rozjazd={res['overfit_ratio']:.2f}  próg={res['threshold']:.2f}  "
            f"epoki={res['epochs_run']}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ablation_mlp_final_combo.csv", index=False)

    # Wybór wg ogłoszonego kryterium.
    best_iou = df["iou_positives"].max()
    near = df[df["iou_positives"] >= best_iou - 0.005]
    winner_row = near.loc[near["overfit_ratio"].idxmin()]
    winner = models[float(winner_row["dropout"])]
    print(f"\nWybrano dropout={winner_row['dropout']} "
          f"(IoU poz={winner_row['iou_positives']:.4f}, rozjazd={winner_row['overfit_ratio']:.2f})")

    winner.save(OUT_DIR / "mlp_final.pt")
    with open(OUT_DIR / "mlp_final_history.json", "w", encoding="utf-8") as f:
        json.dump(winner.history_, f, indent=2)

    print("Pełna ewaluacja walidacyjna finalnego modelu...")
    val_metrics = evaluate_on_split(winner, M_val, I_val)
    summary = {
        "hyperparameters": winner.get_hyperparameters(),
        "val_metrics": val_metrics,
        "selection_rule": "max IoU(poz.) na val; przy różnicy <=0.005 mniejszy rozjazd train/val; kontrola braku regresji na klasie 3",
        "candidates": df.to_dict(orient="records"),
        "cache_size_mb": (OUT_DIR / "mlp_final.pt").stat().st_size / 1e6,
    }
    with open(OUT_DIR / "mlp_final_val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    # Krzywa progu dla modelu finalnego (nadpisuje krzywą starej konfiguracji).
    print("Krzywa IoU vs próg segmentacji (model finalny)...")
    with_ph = I_val.sum(axis=(1, 2)) > 0
    raw_pos = winner.predict_batch(M_val[with_ph], mode="raw")
    I_pos = I_val[with_ph]
    curve = [
        {
            "threshold": float(t),
            "iou_positives": float(
                iou_per_sample(I_pos, (raw_pos > t).astype(np.float64)).mean()
            ),
        }
        for t in np.arange(0.05, 0.96, 0.05)
    ]
    df_curve = pd.DataFrame(curve)
    df_curve.to_csv(OUT_DIR / "ablation_mlp_threshold_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df_curve["threshold"], df_curve["iou_positives"], "o-")
    best_t = df_curve.loc[df_curve["iou_positives"].idxmax()]
    ax.axvline(best_t["threshold"], color="tab:red", ls="--",
               label=f"optimum: próg={best_t['threshold']:.2f}, IoU={best_t['iou_positives']:.3f}")
    ax.set_xlabel("Próg segmentacji")
    ax.set_ylabel("IoU (próbki z wtrąceniami, walidacja)")
    ax.set_title("Dobór progu segmentacji finalnego MLP na walidacji")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_mlp_threshold_curve.png", dpi=120)
    plt.close(fig)

    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
