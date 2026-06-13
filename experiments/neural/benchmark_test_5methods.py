"""
Finalny benchmark 5 metod na zbiorze TESTOWYM: Dummy, CURI, Tikhonow, BWTR, MLP.

Jedyne (jednorazowe) użycie testu przez MLP. Metody klasyczne są odtwarzane
deterministycznie (te same konstruktory i fit co w zamrożonym benchmarku);
skrypt ASERTUJE zgodność ich wyników z zamrożonym phase4_benchmark.csv —
gdyby się różniły, przerywa zamiast nadpisywać historię.

Zakres:
    1. run_benchmark per klasa + "all" dla 5 metod (jedna ewaluacja testu),
    2. agregat "tylko próbki z wtrąceniami" (asymetria pustych próbek:
       MLP na Data0 ma IoU 1.0, klasyczne 0.0 — średnia "all" jest myląca),
    3. ICC/RIE dla wszystkich metod (zestawienie z literaturą),
    4. sparowany test Wilcoxona MLP vs BWTR i MLP vs CURI (IoU per próbka,
       próbki z wtrąceniami),
    5. czasy: trening (jednorazowy) vs inferencja per próbka,
    6. weryfikacja uczciwości FINALNEGO MLP na teście: per klasa (pkt 1),
       galeria najtrudniejszych próbek, testy degeneracyjne wejścia (prior),
    7. spójność val→test MLP (sygnał przeuczenia, gdyby test << val).

Wyniki: benchmark_test_5methods.{csv,md,json} + 2 galerie PNG.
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
from scipy.stats import wilcoxon
from skimage.measure import label as sk_label
from skimage.measure import regionprops

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.data.splits import stratified_split
from ust_toolbox.evaluation.benchmark import run_benchmark, save_benchmark_results
from ust_toolbox.evaluation.metrics import icc_pearson, iou_per_sample, rie
from ust_toolbox.physics.sensitivity_matrix import load_chosen_S
from ust_toolbox.preprocessing.delta import flatten_measurement
from ust_toolbox.preprocessing.null_measurement import estimate_null_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.reconstructors.base import BaseReconstructor
from ust_toolbox.reconstructors.bwtr import BWTRReconstructor
from ust_toolbox.reconstructors.curi import CURIReconstructor
from ust_toolbox.reconstructors.neural import MLPReconstructor
from ust_toolbox.reconstructors.tikhonov import TikhonovReconstructor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlp_validation_analysis import unflatten_to_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
FROZEN_CSV = ROOT / "experiments" / "phase4_benchmark.csv"
RANDOM_STATE = 42


class DummyReconstructor(BaseReconstructor):
    """Losowa rzadka maska (gęstość 5%) — dolny punkt odniesienia."""

    def __init__(self, seed: int = 0, density: float = 0.05) -> None:
        self.seed = seed
        self.density = density

    def fit(self, M, I, M_val=None, I_val=None) -> None:  # noqa: N803
        return None

    def predict(self, M, mode="raw"):  # noqa: N803
        return self.predict_batch(M[None, ...], mode=mode)[0]

    def predict_batch(self, M_batch, mode="raw"):  # noqa: N803
        rng = np.random.default_rng(self.seed)
        out = (rng.random((M_batch.shape[0], 64, 64)) < self.density).astype(np.float64)
        return out.astype(np.uint8) if mode == "segmented" else out

    def get_hyperparameters(self) -> dict:
        return {"seed": self.seed, "density": self.density}


def main() -> None:
    ds = USTDataset(data_dir=ROOT / "data")
    n_ph = ds.n_phantoms
    tr, va, te = stratified_split(n_ph, random_state=RANDOM_STATE)
    M_te, I_te, n_ph_te = ds.measurements[te], ds.masks[te], n_ph[te]

    data0_train = ds.measurements[tr][n_ph[tr] == 0]
    m_null = estimate_null_measurement(preprocess_measurements(data0_train))
    S, _ = load_chosen_S(ROOT / "experiments" / "chosen_S_config.json")

    # ------------------------------------------------------------------ #
    # Odtworzenie metod klasycznych (deterministyczne — jak w zamrożonym  #
    # benchmarku) + pomiar czasu "treningu" (fit z tuningiem na val).     #
    # ------------------------------------------------------------------ #
    print("Fit metod klasycznych (deterministyczne odtworzenie)...")
    fit_times: dict[str, float] = {}
    methods: dict[str, BaseReconstructor] = {"Dummy": DummyReconstructor()}
    for name, rec in (
        ("CURI", CURIReconstructor(S=S, m_null=m_null, use_postprocessing=True)),
        ("Tikhonow", TikhonovReconstructor(S=S, m_null=m_null, target_cond=100.0)),
        ("BWTR", BWTRReconstructor(S=S, m_null=m_null, block_size=8,
                                   n_coefficients=3, target_cond=100.0)),
    ):
        t0 = time.perf_counter()
        rec.fit(ds.measurements[tr], ds.masks[tr], ds.measurements[va], ds.masks[va])
        fit_times[name] = time.perf_counter() - t0
        methods[name] = rec

    mlp = MLPReconstructor.load(OUT_DIR / "mlp_final.pt")
    fit_times["MLP"] = mlp.history_["train_time_s"]
    methods["MLP"] = mlp

    # ------------------------------------------------------------------ #
    # Benchmark na teście — wszystkie metody naraz, per klasa + "all".    #
    # ------------------------------------------------------------------ #
    print("Benchmark 5 metod na teście...")
    df = run_benchmark(methods, M_te, I_te, n_ph_te, per_class=True, verbose=True)

    # Asercja zgodności klasycznych metod z zamrożonym benchmarkiem.
    frozen = pd.read_csv(FROZEN_CSV)
    max_dev = 0.0
    for method in ("CURI", "Tikhonow", "BWTR"):
        for cls in ("all", "0", "1", "2", "3"):
            f = frozen[(frozen.method == method) & (frozen.n_phantoms_class.astype(str) == cls)]
            n = df[(df.method == method) & (df.n_phantoms_class.astype(str) == cls)]
            dev = abs(float(f.iou.iloc[0]) - float(n.iou.iloc[0]))
            max_dev = max(max_dev, dev)
    assert max_dev < 1e-9, f"Wyniki klasycznych odbiegają od zamrożonych: {max_dev}"
    print(f"Zgodnosc z zamrozonym benchmarkiem: max |dIoU| = {max_dev:.2e}")

    save_benchmark_results(df, OUT_DIR / "benchmark_test_5methods.csv")

    # ------------------------------------------------------------------ #
    # Agregat "tylko z wtrąceniami" + ICC/RIE + IoU per próbka.           #
    # ------------------------------------------------------------------ #
    print("Metryki uzupełniające (positives-only, ICC, RIE)...")
    with_ph = I_te.sum(axis=(1, 2)) > 0
    I_pos = I_te[with_ph]
    extra_rows = []
    iou_vectors: dict[str, np.ndarray] = {}
    for name, rec in methods.items():
        raw = rec.predict_batch(M_te, mode="raw")
        seg = rec.predict_batch(M_te, mode="segmented").astype(np.float64)
        vec = iou_per_sample(I_pos, seg[with_ph])
        iou_vectors[name] = vec
        extra_rows.append({
            "method": name,
            "iou_positives": float(vec.mean()),
            "icc_all": icc_pearson(I_te, raw),
            "rie_positives": rie(I_te, raw),  # RIE pomija puste GT z definicji
        })
    df_extra = pd.DataFrame(extra_rows)
    df_extra.to_csv(OUT_DIR / "benchmark_test_extra_metrics.csv", index=False)

    # ------------------------------------------------------------------ #
    # Wilcoxon (sparowany, IoU per próbka, próbki z wtrąceniami).         #
    # ------------------------------------------------------------------ #
    wilcoxon_results = {}
    for opponent in ("BWTR", "CURI"):
        diff = iou_vectors["MLP"] - iou_vectors[opponent]
        stat, p = wilcoxon(iou_vectors["MLP"], iou_vectors[opponent])
        wilcoxon_results[f"MLP_vs_{opponent}"] = {
            "statistic": float(stat),
            "p_value": float(p),
            "median_diff": float(np.median(diff)),
            "n_pairs": int(len(diff)),
            "mlp_better_count": int((diff > 0).sum()),
            "opponent_better_count": int((diff < 0).sum()),
        }

    # ------------------------------------------------------------------ #
    # Galeria najtrudniejszych próbek testowych dla MLP.                  #
    # ------------------------------------------------------------------ #
    print("Galeria najtrudniejszych próbek testowych...")
    pos_idx = np.where(with_ph)[0]
    order = np.argsort(iou_vectors["MLP"])
    hardest = pos_idx[order[:6]]
    raw_mlp_hard = mlp.predict_batch(M_te[hardest], mode="raw")
    seg_mlp_hard = mlp.predict_batch(M_te[hardest], mode="segmented")
    seg_bwtr_hard = methods["BWTR"].predict_batch(M_te[hardest], mode="segmented")

    fig, axes = plt.subplots(6, 4, figsize=(11, 16))
    cols = ["GT", "MLP raw", "MLP segmented", "BWTR segmented"]
    for r, ti in enumerate(hardest):
        for c, img in enumerate([I_te[ti], raw_mlp_hard[r], seg_mlp_hard[r], seg_bwtr_hard[r]]):
            axes[r, c].imshow(img, cmap="viridis", vmin=0, vmax=1)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(cols[c], fontsize=11)
        axes[r, 0].axis("on"); axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        axes[r, 0].set_ylabel(
            f"klasa {n_ph_te[ti]}\nIoU={iou_vectors['MLP'][order[r]]:.2f}", fontsize=9
        )
    fig.suptitle("Najtrudniejsze próbki testowe dla finalnego MLP", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "benchmark_test_mlp_hard_cases.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # Test prioru FINALNEGO modelu (wejścia degeneracyjne).               #
    # ------------------------------------------------------------------ #
    print("Testy degeneracyjne finalnego MLP...")
    rng = np.random.default_rng(RANDOM_STATE)
    delta_te = flatten_measurement(preprocess_measurements(M_te) - mlp.m_null)
    sigma_feat = delta_te.std(axis=0)

    cls3 = pos_idx[n_ph_te[pos_idx] == 3]
    iou_cls3 = iou_vectors["MLP"][np.isin(pos_idx, cls3)]
    ref_ti = int(cls3[np.argsort(np.abs(iou_cls3 - np.median(iou_cls3)))[0]])
    delta_ref = flatten_measurement(preprocess_measurements(M_te[ref_ti]) - mlp.m_null)

    degenerate_inputs = {
        "m_NULL (pusty sygnał)": mlp.m_null.copy(),
        "szum o amplitudzie Δm": unflatten_to_matrix(rng.normal(0.0, sigma_feat), mlp.m_null),
        "szum 2× amplituda Δm": unflatten_to_matrix(rng.normal(0.0, 2.0 * sigma_feat), mlp.m_null),
        "permutacja cech próbki": unflatten_to_matrix(rng.permutation(delta_ref), mlp.m_null),
        "próbka referencyjna ×1": unflatten_to_matrix(delta_ref, mlp.m_null),
        "sygnał ×0.5": unflatten_to_matrix(0.5 * delta_ref, mlp.m_null),
        "sygnał ×2": unflatten_to_matrix(2.0 * delta_ref, mlp.m_null),
    }
    fig, axes = plt.subplots(2, len(degenerate_inputs) + 1, figsize=(22, 6))
    axes[0, 0].imshow(I_te[ref_ti], cmap="viridis", vmin=0, vmax=1)
    axes[0, 0].set_title("GT próbki ref.", fontsize=9)
    axes[0, 0].axis("off"); axes[1, 0].axis("off")
    degenerate_stats: dict[str, dict] = {}
    for c, (name, M_deg) in enumerate(degenerate_inputs.items(), start=1):
        raw = mlp.predict(M_deg, mode="raw")
        seg = mlp.predict(M_deg, mode="segmented")
        degenerate_stats[name] = {
            "n_pixels_predicted": int(seg.sum()),
            "n_components": len(regionprops(sk_label(seg > 0))),
            "raw_max": float(raw.max()),
        }
        axes[0, c].imshow(raw, cmap="viridis", vmin=0, vmax=1)
        axes[0, c].set_title(name, fontsize=9)
        axes[1, c].imshow(seg, cmap="viridis", vmin=0, vmax=1)
        axes[0, c].axis("off"); axes[1, c].axis("off")
    fig.suptitle("Testy prioru finalnego MLP — wejścia degeneracyjne (góra: raw, dół: segmented)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "benchmark_test_mlp_prior_tests.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # Spójność val→test MLP + czasy + podsumowanie.                       #
    # ------------------------------------------------------------------ #
    mlp_all = df[(df.method == "MLP") & (df.n_phantoms_class == "all")].iloc[0]
    times = {
        name: {
            "fit_time_s": fit_times[name] if name in fit_times else 0.0,
            "inference_per_sample_ms": float(
                df[(df.method == name) & (df.n_phantoms_class == "all")].time_per_sample_ms.iloc[0]
            ),
        }
        for name in methods
    }
    with open(OUT_DIR / "mlp_final_val_metrics.json", encoding="utf-8") as f:
        val_iou_pos = json.load(f)["val_metrics"]["iou_positives_only"]

    summary = {
        "frozen_consistency_max_dev": max_dev,
        "test_results": df.to_dict(orient="records"),
        "extra_metrics": df_extra.to_dict(orient="records"),
        "wilcoxon": wilcoxon_results,
        "times": times,
        "mlp_val_vs_test": {
            "val_iou_positives": val_iou_pos,
            "test_iou_positives": float(iou_vectors["MLP"].mean()),
            "test_iou_all": float(mlp_all.iou),
        },
        "degenerate_input_tests": degenerate_stats,
        "reference_sample": {"test_index": ref_ti, "class": int(n_ph_te[ref_ti])},
        "mlp_hyperparameters": mlp.get_hyperparameters(),
    }
    with open(OUT_DIR / "benchmark_test_5methods.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
