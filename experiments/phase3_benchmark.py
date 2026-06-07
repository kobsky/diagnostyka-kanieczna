"""
Faza 3: tuning baseline'ów (CURI, Tikhonow) na walidacji, ewaluacja na teście.
Drugi gate projektu: IoU CURI ≥ 0.3 na klasie '1 fantom'.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # umożliwia import tests.conftest

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.data.splits import stratified_split
from ust_toolbox.evaluation.benchmark import (
    benchmark_summary_table,
    run_benchmark,
    save_benchmark_results,
)
from ust_toolbox.physics.sensitivity_matrix import load_chosen_S
from ust_toolbox.preprocessing.null_measurement import estimate_null_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.reconstructors.curi import CURIReconstructor
from ust_toolbox.reconstructors.tikhonov import TikhonovReconstructor

GATE_THRESHOLD = 0.3
EXAMPLES_PATH = ROOT / "experiments" / "phase3_examples.png"
LAMBDA_CURVE_PATH = ROOT / "experiments" / "tikhonov_lambda_curve.png"
RESULTS_CSV = ROOT / "experiments" / "phase3_benchmark.csv"


def main() -> None:
    print("Ładuję dataset...")
    ds = USTDataset(data_dir=ROOT / "data")
    n_ph = ds.n_phantoms
    train_idx, val_idx, test_idx = stratified_split(n_ph, random_state=42)
    print(f"Split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    # m_null z Data0 treningowego.
    data0_train = ds.measurements[train_idx][n_ph[train_idx] == 0]
    m_null = estimate_null_measurement(preprocess_measurements(data0_train))

    S, _ = load_chosen_S(ROOT / "experiments" / "chosen_S_config.json")

    # === CURI ===
    print("\n=== Tuning CURI na val split ===")
    curi = CURIReconstructor(S=S, m_null=m_null)
    curi.fit(
        ds.measurements[train_idx], ds.masks[train_idx],
        ds.measurements[val_idx], ds.masks[val_idx],
    )
    print(f"CURI best hyperparams: {curi.get_hyperparameters()}")
    print(f"  val IoU = {curi._val_iou:.4f}")

    # === Tikhonow ===
    print("\n=== Tuning Tikhonowa na val split ===")
    tikh = TikhonovReconstructor(S=S, m_null=m_null, target_cond=100.0)
    tikh.fit(
        ds.measurements[train_idx], ds.masks[train_idx],
        ds.measurements[val_idx], ds.masks[val_idx],
    )
    print(f"Tikhonow best hyperparams: {tikh.get_hyperparameters()}")
    print(f"  val IoU = {tikh._val_iou:.4f}")
    tikh.plot_lambda_curve(LAMBDA_CURVE_PATH)
    print(f"Krzywa C(lambda): {LAMBDA_CURVE_PATH}")

    # === Benchmark na test ===
    print("\n=== Benchmark na test split (per klasa) ===")
    results = run_benchmark(
        {"CURI": curi, "Tikhonow": tikh},
        ds.measurements[test_idx], ds.masks[test_idx], n_ph[test_idx],
        per_class=True, verbose=True,
    )
    save_benchmark_results(results, RESULTS_CSV)
    print(benchmark_summary_table(results))
    print("Wyniki per klasa:")
    print(results.to_string(index=False))

    # === Sanity vs Dummy ===
    from tests.conftest import DummyReconstructor
    dummy = DummyReconstructor(seed=0, density=0.05)
    res_dummy = run_benchmark(
        {"Dummy": dummy, "CURI": curi, "Tikhonow": tikh},
        ds.measurements[test_idx], ds.masks[test_idx], n_ph[test_idx],
        per_class=False, verbose=False,
    )
    print("\n=== Sanity check vs Dummy ===")
    print(res_dummy.to_string(index=False))

    # === GATE ===
    curi_iou_c1 = float(results[
        (results.method == "CURI") & (results.n_phantoms_class == 1)
    ]["iou"].iloc[0])
    print("\n" + "=" * 60)
    print(f"GATE: IoU CURI dla klasy '1 fantom' = {curi_iou_c1:.4f}")
    print(f"Prog akceptacji: {GATE_THRESHOLD}")
    if curi_iou_c1 >= GATE_THRESHOLD:
        gate_status = "PASSED"
        print(f"[OK] GATE PASSED — idziemy do BWTR")
    elif curi_iou_c1 >= 0.15:
        gate_status = "PARTIAL"
        print(f"[WARN] GATE PARTIAL (>=0.15) — STOP, raport do uzytkownika")
    else:
        gate_status = "FAILED"
        print(f"[FAIL] GATE FAILED (<0.15) — STOP, pelen raport")

    # === Wizualne przykłady ===
    print("\nGeneruję przykłady wizualne...")
    rng = np.random.default_rng(0)
    idx_c1 = test_idx[n_ph[test_idx] == 1]
    idx_c2 = test_idx[n_ph[test_idx] == 2]
    pick_c1 = rng.choice(idx_c1, size=3, replace=False)
    pick_c2 = rng.choice(idx_c2, size=3, replace=False)
    picks = list(pick_c1) + list(pick_c2)
    labels = ["1 fantom"] * 3 + ["2 fantomy"] * 3

    curi_preds = curi.predict_batch(ds.measurements[picks])
    tikh_preds = tikh.predict_batch(ds.measurements[picks])
    fig, axes = plt.subplots(6, 3, figsize=(9, 18))
    for row, (i, lab) in enumerate(zip(picks, labels)):
        axes[row, 0].imshow(ds.masks[i], cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title(f"GT ({lab}, idx={i})")
        axes[row, 1].imshow(curi_preds[row], cmap="hot", vmin=0, vmax=1)
        axes[row, 1].set_title(f"CURI (IoU={float(_safe_iou(ds.masks[i], curi_preds[row])):.3f})")
        axes[row, 2].imshow(tikh_preds[row], cmap="hot", vmin=0, vmax=1)
        axes[row, 2].set_title(f"Tikhonow (IoU={float(_safe_iou(ds.masks[i], tikh_preds[row])):.3f})")
        for c in range(3):
            axes[row, c].axis("off")
    fig.suptitle("Faza 3: przykłady rekonstrukcji (test split)", y=1.001)
    fig.tight_layout()
    fig.savefig(EXAMPLES_PATH, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano: {EXAMPLES_PATH}")

    # Podsumowanie do JSON.
    summary = {
        "split_sizes": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "curi_hyperparams": curi.get_hyperparameters(),
        "curi_val_iou": curi._val_iou,
        "tikhonov_hyperparams": tikh.get_hyperparameters(),
        "tikhonov_val_iou": tikh._val_iou,
        "test_results_summary": benchmark_summary_table(results),
        "gate": {
            "metric": "CURI IoU on class=1",
            "value": curi_iou_c1,
            "threshold": GATE_THRESHOLD,
            "status": gate_status,
        },
    }
    (ROOT / "experiments" / "phase3_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(f"Zapisano: {ROOT / 'experiments' / 'phase3_summary.json'}")


def _safe_iou(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> float:
    from ust_toolbox.evaluation.metrics import iou
    return iou(y_true, y_pred, threshold)


if __name__ == "__main__":
    main()
