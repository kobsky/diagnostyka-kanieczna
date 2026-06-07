"""Faza 4: benchmark BWTR vs CURI vs Tikhonow vs Dummy na test split."""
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
from ust_toolbox.reconstructors.bwtr import BWTRReconstructor
from ust_toolbox.reconstructors.curi import CURIReconstructor
from ust_toolbox.reconstructors.tikhonov import TikhonovReconstructor

EXAMPLES_PATH = ROOT / "experiments" / "phase4_examples.png"
BEST_WORST_PATH = ROOT / "experiments" / "phase4_best_worst.png"
RESULTS_CSV = ROOT / "experiments" / "phase4_benchmark.csv"


def main() -> None:
    print("Laduje dataset...")
    ds = USTDataset(data_dir=ROOT / "data")
    n_ph = ds.n_phantoms
    tr, va, te = stratified_split(n_ph, random_state=42)
    data0_train = ds.measurements[tr][n_ph[tr] == 0]
    m_null = estimate_null_measurement(preprocess_measurements(data0_train))
    S, _ = load_chosen_S(ROOT / "experiments" / "chosen_S_config.json")

    print("\n=== Fit CURI / Tikhonow / BWTR ===")
    curi = CURIReconstructor(S=S, m_null=m_null, use_postprocessing=True)
    tikh = TikhonovReconstructor(S=S, m_null=m_null, target_cond=100.0)
    bwtr = BWTRReconstructor(
        S=S, m_null=m_null, block_size=8, n_coefficients=3,
        target_cond=100.0,
    )

    curi.fit(ds.measurements[tr], ds.masks[tr], ds.measurements[va], ds.masks[va])
    tikh.fit(ds.measurements[tr], ds.masks[tr], ds.measurements[va], ds.masks[va])
    bwtr.fit(ds.measurements[tr], ds.masks[tr], ds.measurements[va], ds.masks[va])
    print(f"BWTR hyperparams: {bwtr.get_hyperparameters()}")
    print(f"BWTR val IoU: {bwtr._val_iou:.4f}")

    print("\n=== Benchmark na test split ===")
    results = run_benchmark(
        {"CURI": curi, "Tikhonow": tikh, "BWTR": bwtr},
        ds.measurements[te], ds.masks[te], n_ph[te],
        per_class=True, verbose=True,
    )
    save_benchmark_results(results, RESULTS_CSV)
    print(benchmark_summary_table(results))
    print(results.to_string(index=False))

    # Glowne porownanie BWTR vs CURI
    print("\n" + "=" * 60)
    print("GLOWNE PORONANIE: BWTR vs CURI")
    print("=" * 60)
    delta_table = []
    for klasa in ["all", 1, 2, 3]:
        c = results[(results.method == "CURI") & (results.n_phantoms_class == klasa)]
        b = results[(results.method == "BWTR") & (results.n_phantoms_class == klasa)]
        if len(c) == 0 or len(b) == 0:
            continue
        curi_iou = float(c.iou.iloc[0])
        bwtr_iou = float(b.iou.iloc[0])
        delta = bwtr_iou - curi_iou
        arrow = "UP" if delta > 0 else "DOWN"
        print(f"  Klasa {klasa}: CURI={curi_iou:.4f}, BWTR={bwtr_iou:.4f}, "
              f"delta={delta:+.4f} {arrow}")
        delta_table.append({"klasa": klasa, "curi": curi_iou, "bwtr": bwtr_iou, "delta": delta})

    # Galeria 8x5 (2x klasa1 + 3x klasa2 + 3x klasa3)
    print("\nGeneruje galerie 8x5 (phase4_examples.png)...")
    rng = np.random.default_rng(0)
    idx_c1 = te[n_ph[te] == 1]
    idx_c2 = te[n_ph[te] == 2]
    idx_c3 = te[n_ph[te] == 3]
    picks = (
        list(rng.choice(idx_c1, 2, replace=False))
        + list(rng.choice(idx_c2, 3, replace=False))
        + list(rng.choice(idx_c3, 3, replace=False))
    )
    M_pick = ds.measurements[picks]
    masks_pick = ds.masks[picks]
    curi_seg = curi.predict_batch(M_pick, mode="segmented")
    tikh_raw = tikh.predict_batch(M_pick, mode="raw")
    bwtr_raw = bwtr.predict_batch(M_pick, mode="raw")
    bwtr_seg = bwtr.predict_batch(M_pick, mode="segmented")

    fig, axes = plt.subplots(8, 5, figsize=(14, 22))
    col_titles = ["GT", "CURI segmented", "Tikhonow raw", "BWTR raw", "BWTR segmented"]
    for c, t in enumerate(col_titles):
        axes[0, c].set_title(t, fontsize=11)
    for r, idx in enumerate(picks):
        cls = int(n_ph[idx])
        axes[r, 0].imshow(masks_pick[r], cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_ylabel(f"klasa={cls}", fontsize=9)
        iou_c = _iou(masks_pick[r], curi_seg[r])
        axes[r, 1].imshow(curi_seg[r], cmap="gray", vmin=0, vmax=1)
        axes[r, 1].text(2, 60, f"IoU={iou_c:.3f}", color="lime", fontsize=10,
                        bbox=dict(facecolor="black", alpha=0.6))
        axes[r, 2].imshow(tikh_raw[r], cmap="hot", vmin=0, vmax=1)
        axes[r, 3].imshow(bwtr_raw[r], cmap="hot", vmin=0, vmax=1)
        iou_b = _iou(masks_pick[r], bwtr_seg[r])
        axes[r, 4].imshow(bwtr_seg[r], cmap="gray", vmin=0, vmax=1)
        axes[r, 4].text(2, 60, f"IoU={iou_b:.3f}", color="lime", fontsize=10,
                        bbox=dict(facecolor="black", alpha=0.6))
        for c in range(5):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
    fig.suptitle("Faza 4: rekonstrukcje CURI / Tikhonow / BWTR (test split)", y=1.001)
    fig.tight_layout()
    fig.savefig(EXAMPLES_PATH, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano: {EXAMPLES_PATH}")

    # Best/worst BWTR vs CURI per probka (delta IoU)
    print("\nGeneruje best/worst (phase4_best_worst.png)...")
    sub = te[n_ph[te] >= 1]
    masks_sub = ds.masks[sub]
    curi_seg_sub = curi.predict_batch(ds.measurements[sub], mode="segmented")
    bwtr_seg_sub = bwtr.predict_batch(ds.measurements[sub], mode="segmented")
    bwtr_raw_sub = bwtr.predict_batch(ds.measurements[sub], mode="raw")
    iou_curi = np.array([_iou(masks_sub[i], curi_seg_sub[i]) for i in range(len(sub))])
    iou_bwtr = np.array([_iou(masks_sub[i], bwtr_seg_sub[i]) for i in range(len(sub))])
    deltas = iou_bwtr - iou_curi
    top3 = np.argsort(deltas)[-3:][::-1]
    bot3 = np.argsort(deltas)[:3]
    picks2 = list(top3) + list(bot3)
    labels2 = ["BEST"] * 3 + ["WORST"] * 3
    fig, axes = plt.subplots(6, 3, figsize=(10, 18))
    for r, (i, lab) in enumerate(zip(picks2, labels2)):
        axes[r, 0].imshow(masks_sub[i], cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_title(f"{lab}: GT (klasa={int(n_ph[sub[i]])})")
        axes[r, 1].imshow(curi_seg_sub[i], cmap="gray", vmin=0, vmax=1)
        axes[r, 1].set_title(f"CURI IoU={iou_curi[i]:.3f}")
        axes[r, 2].imshow(bwtr_raw_sub[i], cmap="hot", vmin=0, vmax=1)
        axes[r, 2].set_title(
            f"BWTR raw  IoU(seg)={iou_bwtr[i]:.3f}  d={deltas[i]:+.3f}"
        )
        for c in range(3):
            axes[r, c].axis("off")
    fig.suptitle("BWTR vs CURI: 3 best / 3 worst (test split, klasy z fantomami)",
                 y=1.001)
    fig.tight_layout()
    fig.savefig(BEST_WORST_PATH, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano: {BEST_WORST_PATH}")

    summary = {
        "curi_hyperparams": curi.get_hyperparameters(),
        "tikhonov_hyperparams": tikh.get_hyperparameters(),
        "bwtr_hyperparams": bwtr.get_hyperparameters(),
        "bwtr_val_iou": float(bwtr._val_iou) if bwtr._val_iou is not None else None,
        "test_results_md": benchmark_summary_table(results),
        "bwtr_vs_curi_delta": delta_table,
    }
    (ROOT / "experiments" / "phase4_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(f"Zapisano: {ROOT / 'experiments' / 'phase4_summary.json'}")


if __name__ == "__main__":
    main()
