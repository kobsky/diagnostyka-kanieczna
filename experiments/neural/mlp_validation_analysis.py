"""
Weryfikacja uczciwości wyniku MLP w konfiguracji startowej (val IoU 0.926).

Cztery pytania (wszystko na walidacji, test nietknięty):
1. Czy metryki MLP i BWTR liczone są IDENTYCZNĄ ścieżką? → obie metody
   ewaluowane tą samą funkcją `run_benchmark` na tej samej walidacji
   (predict_batch raw + segmented → compute_all_metrics).
2. Czy IoU jest stabilne per klasa fantomów (0/1/2/3)?
3. Jak wyglądają rekonstrukcje najtrudniejszych próbek? → galeria
   GT | MLP raw | MLP segmented | BWTR segmented.
4. Czy model rysuje wyuczony kształt niezależnie od sygnału? → statystyka
   kształtów fantomów w GT + testy degeneracyjne wejścia (m_NULL, szum,
   permutacja cech, skalowanie sygnału).

Wyniki: mlp_validation_analysis.json + benchmark CSV + 2 galerie PNG.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.measure import label, regionprops

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.data.splits import stratified_split
from ust_toolbox.evaluation.benchmark import run_benchmark
from ust_toolbox.evaluation.metrics import iou_per_sample
from ust_toolbox.preprocessing.delta import flatten_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.reconstructors.bwtr import BWTRReconstructor
from ust_toolbox.reconstructors.neural import MLPReconstructor

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42

# Indeksy górnego trójkąta — do rekonstrukcji macierzy z permutowanego wektora.
_TRIU = np.triu_indices(21, k=1)


def unflatten_to_matrix(vec: np.ndarray, m_null: np.ndarray) -> np.ndarray:
    """Odwrotność flatten_measurement: wektor 210 → symetryczna macierz 21×21 + m_NULL."""
    delta = np.zeros((21, 21))
    delta[_TRIU] = vec
    delta[(_TRIU[1], _TRIU[0])] = vec
    return m_null + delta


def shape_statistics(masks: np.ndarray) -> dict:
    """Statystyka kształtów fantomów w GT: pole, ekscentryczność, średnica."""
    areas, eccs, diams = [], [], []
    for k in range(masks.shape[0]):
        for p in regionprops(label(masks[k] > 0.5)):
            areas.append(p.area)
            eccs.append(p.eccentricity)
            diams.append(p.equivalent_diameter)
    areas = np.array(areas)
    return {
        "n_phantoms_total": int(len(areas)),
        "area_px": {
            "min": float(areas.min()), "p25": float(np.percentile(areas, 25)),
            "median": float(np.median(areas)), "p75": float(np.percentile(areas, 75)),
            "max": float(areas.max()),
        },
        "eccentricity_median": float(np.median(eccs)),
        "equivalent_diameter_median": float(np.median(diams)),
        "unique_areas": int(len(np.unique(areas))),
    }


def main() -> dict:
    dataset = USTDataset(data_dir=ROOT / "data")
    train_idx, val_idx, _ = stratified_split(dataset.n_phantoms, random_state=RANDOM_STATE)
    M_train, I_train = dataset.measurements[train_idx], dataset.masks[train_idx]
    M_val, I_val = dataset.measurements[val_idx], dataset.masks[val_idx]
    n_phantoms_val = dataset.n_phantoms[val_idx]

    mlp = MLPReconstructor.load(OUT_DIR / "mlp_baseline.pt")

    print("Fit BWTR (tuning na tej samej walidacji co MLP)...")
    bwtr = BWTRReconstructor()
    bwtr.fit(M_train, I_train, M_val, I_val)

    # ---------------------------------------------------------------- #
    # 1+2. Identyczna ścieżka metryk + IoU per klasa: run_benchmark     #
    #      dla OBU metod naraz, na tej samej walidacji.                 #
    # ---------------------------------------------------------------- #
    print("Benchmark MLP + BWTR na walidacji (wspólna ścieżka metryk)...")
    df = run_benchmark(
        {"MLP": mlp, "BWTR": bwtr},
        M_val, I_val, n_phantoms_val,
        per_class=True, verbose=False,
    )
    df.to_csv(OUT_DIR / "mlp_validation_benchmark_val.csv", index=False)

    # Rozkład IoU per próbka (MLP, tylko próbki z wtrąceniami).
    with_ph = I_val.sum(axis=(1, 2)) > 0
    seg_mlp = mlp.predict_batch(M_val, mode="segmented")
    iou_mlp = iou_per_sample(I_val[with_ph], seg_mlp[with_ph].astype(np.float64))
    iou_dist = {
        "min": float(iou_mlp.min()), "p5": float(np.percentile(iou_mlp, 5)),
        "p25": float(np.percentile(iou_mlp, 25)), "median": float(np.median(iou_mlp)),
        "p75": float(np.percentile(iou_mlp, 75)), "max": float(iou_mlp.max()),
        "n_below_0.5": int((iou_mlp < 0.5).sum()),
        "n_below_0.8": int((iou_mlp < 0.8).sum()),
        "n_samples": int(with_ph.sum()),
    }

    # ---------------------------------------------------------------- #
    # 3. Galeria najtrudniejszych próbek (najniższe IoU MLP).           #
    # ---------------------------------------------------------------- #
    print("Galeria najtrudniejszych próbek...")
    pos_idx = np.where(with_ph)[0]
    hardest = pos_idx[np.argsort(iou_mlp)[:6]]
    raw_mlp = mlp.predict_batch(M_val[hardest], mode="raw")
    seg_bwtr_hard = bwtr.predict_batch(M_val[hardest], mode="segmented")

    fig, axes = plt.subplots(6, 4, figsize=(11, 16))
    cols = ["GT", "MLP raw", "MLP segmented", "BWTR segmented"]
    for r, vi in enumerate(hardest):
        imgs = [I_val[vi], raw_mlp[r], seg_mlp[vi], seg_bwtr_hard[r]]
        for c, img in enumerate(imgs):
            axes[r, c].imshow(img, cmap="viridis", vmin=0, vmax=1)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(cols[c], fontsize=11)
        axes[r, 0].set_ylabel(f"val[{vi}]")
        axes[r, 0].axis("on"); axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        axes[r, 0].set_ylabel(
            f"klasa {n_phantoms_val[vi]}\nIoU={iou_mlp[np.where(pos_idx == vi)[0][0]]:.2f}",
            fontsize=9,
        )
    fig.suptitle("Najtrudniejsze próbki walidacyjne dla MLP (najniższe IoU)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mlp_validation_gallery_hard.png", dpi=120)
    plt.close(fig)

    # ---------------------------------------------------------------- #
    # 4. Test prioru: statystyka kształtów GT + wejścia degeneracyjne.  #
    # ---------------------------------------------------------------- #
    print("Statystyka kształtów fantomów w GT (walidacja)...")
    shapes = shape_statistics(I_val[with_ph])

    print("Testy degeneracyjne wejścia...")
    rng = np.random.default_rng(RANDOM_STATE)
    m_null = mlp.m_null

    # Realistyczna amplituda sygnału: std Δm per cecha na walidacji.
    delta_val = flatten_measurement(preprocess_measurements(M_val) - m_null)
    sigma_feat = delta_val.std(axis=0)

    # Próbka referencyjna: 3-fantomowa z medianowym IoU (typowy przypadek).
    cls3 = pos_idx[n_phantoms_val[pos_idx] == 3]
    iou_cls3 = iou_mlp[np.isin(pos_idx, cls3)]
    ref_vi = int(cls3[np.argsort(np.abs(iou_cls3 - np.median(iou_cls3)))[0]])
    delta_ref = flatten_measurement(preprocess_measurements(M_val[ref_vi]) - m_null)

    degenerate_inputs = {
        "m_NULL (pusty sygnał)": m_null.copy(),
        "szum o amplitudzie Δm": unflatten_to_matrix(
            rng.normal(0.0, sigma_feat), m_null
        ),
        "szum 2× amplituda Δm": unflatten_to_matrix(
            rng.normal(0.0, 2.0 * sigma_feat), m_null
        ),
        "permutacja cech próbki": unflatten_to_matrix(
            rng.permutation(delta_ref), m_null
        ),
        "próbka referencyjna ×1": unflatten_to_matrix(delta_ref, m_null),
        "sygnał ×0.5": unflatten_to_matrix(0.5 * delta_ref, m_null),
        "sygnał ×2": unflatten_to_matrix(2.0 * delta_ref, m_null),
    }

    fig, axes = plt.subplots(2, len(degenerate_inputs) + 1, figsize=(22, 6))
    axes[0, 0].imshow(I_val[ref_vi], cmap="viridis", vmin=0, vmax=1)
    axes[0, 0].set_title("GT próbki ref.", fontsize=9)
    axes[1, 0].axis("off")
    axes[0, 0].axis("off")

    degenerate_stats: dict[str, dict] = {}
    for c, (name, M_deg) in enumerate(degenerate_inputs.items(), start=1):
        raw = mlp.predict(M_deg, mode="raw")
        seg = mlp.predict(M_deg, mode="segmented")
        n_comp = len(regionprops(label(seg > 0)))
        degenerate_stats[name] = {
            "n_pixels_predicted": int(seg.sum()),
            "n_components": n_comp,
            "raw_max": float(raw.max()),
        }
        axes[0, c].imshow(raw, cmap="viridis", vmin=0, vmax=1)
        axes[0, c].set_title(name, fontsize=9)
        axes[1, c].imshow(seg, cmap="viridis", vmin=0, vmax=1)
        for ax in (axes[0, c], axes[1, c]):
            ax.axis("off")
    axes[0, 1].set_ylabel("raw")
    axes[1, 1].set_ylabel("segmented")
    fig.suptitle(
        "Testy prioru MLP: odpowiedź na wejścia degeneracyjne "
        "(górny rząd: raw, dolny: segmented)", fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mlp_validation_prior_tests.png", dpi=120)
    plt.close(fig)

    summary = {
        "benchmark_val": df.to_dict(orient="records"),
        "bwtr_hyperparameters": bwtr.get_hyperparameters(),
        "mlp_iou_distribution_positives": iou_dist,
        "gt_shape_statistics_val": shapes,
        "degenerate_input_tests": degenerate_stats,
        "reference_sample": {"val_index": ref_vi, "class": int(n_phantoms_val[ref_vi])},
    }
    with open(OUT_DIR / "mlp_validation_analysis.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))
    return summary


if __name__ == "__main__":
    main()
