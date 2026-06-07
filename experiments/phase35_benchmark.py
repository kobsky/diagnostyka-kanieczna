"""
Faza 3.5: re-benchmark CURI z postprocessingiem adaptywnym.
Tikhonow bez zmian (celowo, jako negative result).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.data.splits import stratified_split
from ust_toolbox.evaluation.benchmark import (
    benchmark_summary_table,
    run_benchmark,
    save_benchmark_results,
)
from ust_toolbox.evaluation.metrics import iou as _iou
from ust_toolbox.physics.sensitivity_matrix import load_chosen_S
from ust_toolbox.preprocessing.null_measurement import estimate_null_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.reconstructors.curi import CURIReconstructor
from ust_toolbox.reconstructors.tikhonov import TikhonovReconstructor

GATE_THRESHOLD = 0.20
GATE_BORDERLINE = 0.12
EXAMPLES_PATH = ROOT / "experiments" / "phase35_examples.png"
RESULTS_CSV = ROOT / "experiments" / "phase35_benchmark.csv"
OLD_CSV = ROOT / "experiments" / "phase3_benchmark.csv"


def main() -> None:
    print("Laduje dataset...")
    ds = USTDataset(data_dir=ROOT / "data")
    n_ph = ds.n_phantoms
    train_idx, val_idx, test_idx = stratified_split(n_ph, random_state=42)

    data0_train = ds.measurements[train_idx][n_ph[train_idx] == 0]
    m_null = estimate_null_measurement(preprocess_measurements(data0_train))
    S, _ = load_chosen_S(ROOT / "experiments" / "chosen_S_config.json")

    curi = CURIReconstructor(S=S, m_null=m_null, use_postprocessing=True)
    tikh = TikhonovReconstructor(S=S, m_null=m_null, target_cond=100.0)

    print("\n=== Tuning CURI (core + postprocessing) ===")
    curi.fit(
        ds.measurements[train_idx], ds.masks[train_idx],
        ds.measurements[val_idx], ds.masks[val_idx],
    )
    print(f"CURI hyperparams: {curi.get_hyperparameters()}")
    print(f"  val IoU raw (core tuning): {curi._val_iou_raw:.4f}")
    print(f"  val IoU macro (post tuning): {curi._val_iou:.4f}")

    print("\n=== Tuning Tikhonowa (bez postprocessingu, jako negative result) ===")
    tikh.fit(
        ds.measurements[train_idx], ds.masks[train_idx],
        ds.measurements[val_idx], ds.masks[val_idx],
    )
    print(f"Tikhonow hyperparams: {tikh.get_hyperparameters()}")

    print("\n=== Benchmark na test split ===")
    results = run_benchmark(
        {"CURI": curi, "Tikhonow": tikh},
        ds.measurements[test_idx], ds.masks[test_idx], n_ph[test_idx],
        per_class=True, verbose=True,
    )
    save_benchmark_results(results, RESULTS_CSV)
    print(benchmark_summary_table(results))
    print(results.to_string(index=False))

    # Porownanie before/after dla CURI
    if OLD_CSV.exists():
        old = pd.read_csv(OLD_CSV)
        print("\n=== CURI before (phase3) vs after (phase3.5) ===")
        for cls in ["all", "0", "1", "2", "3"]:
            try:
                v_old = old[(old.method == "CURI") & (old.n_phantoms_class.astype(str) == cls)]
                v_new = results[(results.method == "CURI") & (results.n_phantoms_class.astype(str) == cls)]
                if len(v_old) == 0 or len(v_new) == 0:
                    continue
                io_old = float(v_old.iou.iloc[0])
                io_new = float(v_new.iou.iloc[0])
                pe_old = float(v_old.phantom_error.iloc[0])
                pe_new = float(v_new.phantom_error.iloc[0])
                print(f"  klasa {cls:>4s}: IoU {io_old:.4f} -> {io_new:.4f}  "
                      f"(delta={io_new-io_old:+.4f})  "
                      f"phantom_err {pe_old:.2f} -> {pe_new:.2f} px")
            except Exception as e:
                print(f"  klasa {cls}: blad porownania ({e})")

    # === GATE (revised) ===
    curi_iou_c1 = float(results[
        (results.method == "CURI") & (results.n_phantoms_class == 1)
    ]["iou"].iloc[0])
    print("\n" + "=" * 60)
    print(f"GATE (revised): IoU CURI klasa '1 fantom' = {curi_iou_c1:.4f}")
    print(f"Prog akceptacji: {GATE_THRESHOLD}")
    if curi_iou_c1 >= GATE_THRESHOLD:
        gate_status = "PASSED"
        print(f"[OK] GATE PASSED — idziemy do BWTR")
    elif curi_iou_c1 >= GATE_BORDERLINE:
        gate_status = "BORDERLINE"
        print(f"[WARN] GATE BORDERLINE (>={GATE_BORDERLINE}) — do BWTR, "
              f"udokumentowane ograniczenie")
    else:
        gate_status = "FAILED"
        print(f"[FAIL] GATE FAILED (<{GATE_BORDERLINE}) — STOP, analiza")

    # === Wizualne przyklady: 4 kolumny ===
    print("\nGeneruje przyklady wizualne (4-kolumnowe)...")
    rng = np.random.default_rng(0)
    idx_c1 = test_idx[n_ph[test_idx] == 1]
    idx_c2 = test_idx[n_ph[test_idx] == 2]
    pick_c1 = rng.choice(idx_c1, size=3, replace=False)
    pick_c2 = rng.choice(idx_c2, size=3, replace=False)
    picks = list(pick_c1) + list(pick_c2)
    labels = ["1 fantom"] * 3 + ["2 fantomy"] * 3

    curi_raw = curi.predict_batch(ds.measurements[picks], mode="raw")
    curi_seg = curi.predict_batch(ds.measurements[picks], mode="segmented")
    tikh_raw = tikh.predict_batch(ds.measurements[picks], mode="raw")

    fig, axes = plt.subplots(6, 4, figsize=(13, 18))
    for row, (i, lab) in enumerate(zip(picks, labels)):
        axes[row, 0].imshow(ds.masks[i], cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title(f"GT ({lab}, idx={i})")
        axes[row, 1].imshow(curi_raw[row], cmap="hot", vmin=0, vmax=1)
        axes[row, 1].set_title("CURI raw")
        iou_seg = _iou(ds.masks[i], curi_seg[row])
        axes[row, 2].imshow(curi_seg[row], cmap="gray", vmin=0, vmax=1)
        axes[row, 2].set_title(f"CURI segmented (IoU={iou_seg:.3f})")
        axes[row, 3].imshow(tikh_raw[row], cmap="hot", vmin=0, vmax=1)
        axes[row, 3].set_title("Tikhonow raw")
        for c in range(4):
            axes[row, c].axis("off")
    fig.suptitle("Faza 3.5: rekonstrukcje z postprocessingiem (test split)", y=1.001)
    fig.tight_layout()
    fig.savefig(EXAMPLES_PATH, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano: {EXAMPLES_PATH}")

    summary = {
        "curi_hyperparams": curi.get_hyperparameters(),
        "curi_val_iou_raw": float(curi._val_iou_raw),
        "curi_val_iou_macro_post": float(curi._val_iou),
        "tikhonov_hyperparams": tikh.get_hyperparameters(),
        "gate": {
            "metric": "CURI IoU on class=1",
            "value": curi_iou_c1,
            "threshold": GATE_THRESHOLD,
            "borderline": GATE_BORDERLINE,
            "status": gate_status,
        },
        "test_results_md": benchmark_summary_table(results),
    }
    (ROOT / "experiments" / "phase35_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(f"Zapisano: {ROOT / 'experiments' / 'phase35_summary.json'}")


if __name__ == "__main__":
    main()
