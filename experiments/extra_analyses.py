"""
Analizy uzupełniające (po audycie) — Projekt 1 UST/BWTR.

Skrypt NIE przelicza rekonstrukcji od zera w sensie strojenia hiperparametrów:
buduje rekonstruktory z zamrożonych hiperparametrów (`phase4_summary.json`),
odtwarza predykcje na zbiorze testowym i liczy dodatkowe analizy:

    2.1  Test Wilcoxona (sparowany) IoU per próbka: BWTR vs CURI (ogólnie + per klasa)
    2.2  Macierz pomyłek liczby wykrytych fantomów (CURI, BWTR, Tikhonow)
    2.3  Entropia Shannona rekonstrukcji ciągłej per metoda + GT
    2.5  Tabela czasów rekonstrukcji (predict per próbka)
    2.6  Krzywa L doboru λ w BWTR

m_NULL liczone WYŁĄCZNIE z próbek klasy 0 zbioru treningowego — spójnie z
`phase4_benchmark.py` (brak data leakage). Wyniki → `extra_analyses.json`.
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
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.data.splits import stratified_split
from ust_toolbox.evaluation.metrics import (
    count_components,
    image_entropy,
    iou,
    iou_per_sample,
)
from ust_toolbox.physics.sensitivity_matrix import load_chosen_S
from ust_toolbox.preprocessing.delta import flatten_measurement
from ust_toolbox.preprocessing.null_measurement import estimate_null_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.reconstructors.bwtr import BWTRReconstructor
from ust_toolbox.reconstructors.curi import CURIReconstructor
from ust_toolbox.reconstructors.tikhonov import TikhonovReconstructor

SUMMARY = ROOT / "experiments" / "phase4_summary.json"
OUT_JSON = ROOT / "experiments" / "extra_analyses.json"
CONF_PNG = ROOT / "experiments" / "extra_confusion.png"
ENTROPY_PNG = ROOT / "experiments" / "extra_entropy.png"
LCURVE_PNG = ROOT / "experiments" / "extra_lcurve.png"


# --------------------------------------------------------------------------- #
# Budowa rekonstruktorów z zamrożonych hiperparametrów (jak w notebooku).
# --------------------------------------------------------------------------- #
def build_curi(S, m_null, h):
    curi = CURIReconstructor(
        S=S, m_null=m_null,
        log_sigma=h["log_sigma"], smooth_sigma=h["smooth_sigma"],
        normalize_per_pixel=h["normalize_per_pixel"], sign=h["sign"],
        use_postprocessing=h["use_postprocessing"],
        post_relative_peak_threshold=h["post_relative_peak_threshold"],
        post_region_threshold_factor=h["post_region_threshold_factor"],
        post_min_component_size=h["post_min_component_size"],
        post_max_component_size=h["post_max_component_size"],
    )
    if h.get("simple_threshold") is not None:
        curi._simple_threshold = h["simple_threshold"]
    return curi


def build_tikhonov(S, m_null, h):
    return TikhonovReconstructor(
        S=S, m_null=m_null,
        lambda_=h["lambda_"], target_cond=h["target_cond"],
        sign=h["sign"], smooth_sigma=h["smooth_sigma"],
    )


def build_bwtr(S, m_null, h):
    return BWTRReconstructor(
        S=S, m_null=m_null,
        block_size=h["block_size"], n_coefficients=h["n_coefficients"],
        lambda_=h["lambda_"], target_cond=h["target_cond"],
        sign=h["sign"], smooth_sigma=h["smooth_sigma"], symmetric=h["symmetric"],
        use_postprocessing=h["use_postprocessing"],
        simple_threshold=h["simple_threshold"],
    )


def main() -> None:
    print("Ładuję dataset i odtwarzam split (seed=42)...")
    ds = USTDataset(data_dir=ROOT / "data")
    n_ph = ds.n_phantoms
    tr, va, te = stratified_split(n_ph, random_state=42)

    # m_NULL — wyłącznie z klasy 0 zbioru TRENINGOWEGO (brak leakage).
    data0_train = ds.measurements[tr][n_ph[tr] == 0]
    m_null = estimate_null_measurement(preprocess_measurements(data0_train))
    S, _ = load_chosen_S(ROOT / "experiments" / "chosen_S_config.json")

    summ = json.loads(SUMMARY.read_text(encoding="utf-8"))
    curi = build_curi(S, m_null, summ["curi_hyperparams"])
    tikh = build_tikhonov(S, m_null, summ["tikhonov_hyperparams"])
    bwtr = build_bwtr(S, m_null, summ["bwtr_hyperparams"])

    M_test, I_test, c_test = ds.measurements[te], ds.masks[te], n_ph[te]
    M_val, I_val, c_val = ds.measurements[va], ds.masks[va], n_ph[va]

    # Predykcje na teście (raw + segmented), liczone raz.
    print("Liczę predykcje na zbiorze testowym...")
    seg = {
        "CURI": curi.predict_batch(M_test, mode="segmented"),
        "Tikhonow": tikh.predict_batch(M_test, mode="segmented"),
        "BWTR": bwtr.predict_batch(M_test, mode="segmented"),
    }
    raw = {
        "CURI": curi.predict_batch(M_test, mode="raw"),
        "Tikhonow": tikh.predict_batch(M_test, mode="raw"),
        "BWTR": bwtr.predict_batch(M_test, mode="raw"),
    }

    # Sanity-check: zagregowane IoU musi zgadzać się z cache (0.2445 / 0.2395).
    iou_check = {m: round(iou(I_test, seg[m]), 4) for m in seg}
    print("Sanity IoU (test, all):", iou_check)

    out: dict = {
        "meta": {
            "m_null_source": "train-only (klasa 0 ze zbioru treningowego)",
            "split_seed": 42,
            "n_test": int(len(te)),
            "iou_sanity_check": iou_check,
        }
    }

    # ----------------------------------------------------------------------- #
    # 2.1  Wilcoxon signed-rank: BWTR vs CURI (IoU per próbka, klasy 1-3).
    # ----------------------------------------------------------------------- #
    print("2.1  Test Wilcoxona BWTR vs CURI...")
    iou_bwtr_s = iou_per_sample(I_test, seg["BWTR"])
    iou_curi_s = iou_per_sample(I_test, seg["CURI"])

    def wilcoxon_block(mask_sel):
        a = iou_bwtr_s[mask_sel]
        b = iou_curi_s[mask_sel]
        diff = a - b
        n = int(mask_sel.sum())
        res = {
            "n": n,
            "median_diff": float(np.median(diff)),
            "mean_diff": float(diff.mean()),
            "bwtr_wins": int((diff > 1e-9).sum()),
            "ties": int((np.abs(diff) <= 1e-9).sum()),
            "curi_wins": int((diff < -1e-9).sum()),
        }
        # Wilcoxon wymaga niezerowych różnic; przy samych remisach — brak testu.
        if np.any(np.abs(diff) > 1e-9):
            stat, p = wilcoxon(a, b)
            res["statistic"] = float(stat)
            res["p_value"] = float(p)
        else:
            res["statistic"] = None
            res["p_value"] = None
        return res

    with_ph = c_test >= 1
    wil = {"all_phantom_classes": wilcoxon_block(with_ph)}
    for cls in (1, 2, 3):
        wil[f"class_{cls}"] = wilcoxon_block(c_test == cls)
    out["wilcoxon_bwtr_vs_curi"] = wil

    # ----------------------------------------------------------------------- #
    # 2.2  Macierz pomyłek liczby fantomów — próg min. komponentu z walidacji.
    # ----------------------------------------------------------------------- #
    print("2.2  Macierz pomyłek liczby fantomów...")
    seg_val = {
        "CURI": curi.predict_batch(M_val, mode="segmented"),
        "BWTR": bwtr.predict_batch(M_val, mode="segmented"),
    }

    def predicted_counts(seg_batch, min_size):
        return np.array(
            [min(count_components(seg_batch[i], min_size=min_size), 3)
             for i in range(seg_batch.shape[0])]
        )

    # Strojenie progu: maksymalizujemy średnią accuracy (CURI+BWTR) na walidacji.
    candidate_sizes = [1, 3, 5, 10]
    best_size, best_acc = None, -1.0
    tuning = {}
    for ms in candidate_sizes:
        acc_c = float((predicted_counts(seg_val["CURI"], ms) == c_val).mean())
        acc_b = float((predicted_counts(seg_val["BWTR"], ms) == c_val).mean())
        mean_acc = (acc_c + acc_b) / 2.0
        tuning[str(ms)] = {"val_acc_curi": round(acc_c, 4),
                           "val_acc_bwtr": round(acc_b, 4),
                           "val_acc_mean": round(mean_acc, 4)}
        if mean_acc > best_acc:
            best_acc, best_size = mean_acc, ms

    def confusion_4x4(seg_batch, true_counts, min_size):
        pred = predicted_counts(seg_batch, min_size)
        cm = np.zeros((4, 4), dtype=int)
        for t, p in zip(true_counts, pred):
            cm[int(t), int(p)] += 1
        return cm, pred

    conf = {"min_size_px": best_size, "tuning_on_val": tuning, "methods": {}}
    cms = {}
    for m in ("CURI", "BWTR", "Tikhonow"):
        cm, pred = confusion_4x4(seg[m], c_test, best_size)
        acc = float((pred == c_test).mean())
        cms[m] = cm
        conf["methods"][m] = {
            "confusion_matrix": cm.tolist(),
            "count_accuracy": round(acc, 4),
        }
    out["phantom_count_confusion"] = conf

    # Heatmapy CURI + BWTR (+ Tikhonow).
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, m in zip(axes, ("CURI", "BWTR", "Tikhonow")):
        cm = cms[m]
        im = ax.imshow(cm, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_title(f"{m} (acc={conf['methods'][m]['count_accuracy']:.2f})")
        ax.set_xlabel("przewidziana liczba fantomów")
        ax.set_ylabel("rzeczywista liczba fantomów")
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"Macierz pomyłek liczby fantomów (próg komponentu = {best_size}px)")
    fig.tight_layout()
    fig.savefig(CONF_PNG, dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ----------------------------------------------------------------------- #
    # 2.3  Entropia Shannona rekonstrukcji ciągłej + GT.
    # ----------------------------------------------------------------------- #
    print("2.3  Entropia obrazu...")
    ent = {}
    for m in ("CURI", "Tikhonow", "BWTR"):
        vals = np.array([image_entropy(raw[m][i]) for i in range(raw[m].shape[0])])
        ent[m] = {"mean": float(vals.mean()), "std": float(vals.std())}
    gt_vals = np.array([image_entropy(I_test[i]) for i in range(I_test.shape[0])])
    ent["GT"] = {"mean": float(gt_vals.mean()), "std": float(gt_vals.std())}
    out["image_entropy_bits"] = ent

    fig, ax = plt.subplots(figsize=(6, 4))
    names = ["CURI", "Tikhonow", "BWTR", "GT"]
    means = [ent[n]["mean"] for n in names]
    stds = [ent[n]["std"] for n in names]
    ax.bar(names, means, yerr=stds, capsize=4,
           color=["#4C72B0", "#C44E52", "#55A868", "#8172B2"])
    ax.set_ylabel("entropia [bity]")
    ax.set_title("Entropia Shannona rekonstrukcji ciągłej vs maski referencyjne")
    fig.tight_layout()
    fig.savefig(ENTROPY_PNG, dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ----------------------------------------------------------------------- #
    # 2.5  Tabela czasów rekonstrukcji (predict per próbka).
    # ----------------------------------------------------------------------- #
    print("2.5  Czasy rekonstrukcji...")
    n_time = min(100, M_test.shape[0])
    timing = {}
    recs = {"CURI": curi, "Tikhonow": tikh, "BWTR": bwtr}
    for m, rec in recs.items():
        rec.predict(M_test[0], mode="segmented")  # warm-up
        ts = []
        for i in range(n_time):
            t0 = time.perf_counter()
            rec.predict(M_test[i], mode="segmented")
            ts.append((time.perf_counter() - t0) * 1e3)
        timing[m] = {"ms_per_sample_mean": float(np.mean(ts)),
                     "ms_per_sample_std": float(np.std(ts)),
                     "n_samples": n_time}
    out["reconstruction_timing"] = timing

    # ----------------------------------------------------------------------- #
    # 2.6  Krzywa L dla λ w BWTR (norma rozwiązania vs norma residuum).
    # ----------------------------------------------------------------------- #
    print("2.6  Krzywa L (BWTR)...")
    lam_final = float(summ["bwtr_hyperparams"]["lambda_"])
    sub = M_val[: min(100, M_val.shape[0])]
    delta = preprocess_measurements(sub) - m_null
    dvec = flatten_measurement(delta, symmetric=bwtr.symmetric)  # (K, n_meas)
    U, sg, Vt = bwtr._U, bwtr._sigma, bwtr._Vt
    J = bwtr._J_DCT
    UtD = U.T @ dvec.T  # (r, K)

    lam_grid = np.geomspace(0.1, 1000.0, 15)
    sol_norms, res_norms = [], []
    for lam in lam_grid:
        d = sg / (sg ** 2 + lam)
        b = (Vt.T @ (d[:, None] * UtD))  # (n_unknowns, K)
        resid = J @ b - dvec.T          # (n_meas, K)
        sol_norms.append(float(np.linalg.norm(b, axis=0).mean()))
        res_norms.append(float(np.linalg.norm(resid, axis=0).mean()))
    sol_norms = np.array(sol_norms)
    res_norms = np.array(res_norms)

    # Punkt dla λ finalnego.
    d_f = sg / (sg ** 2 + lam_final)
    b_f = Vt.T @ (d_f[:, None] * UtD)
    resid_f = J @ b_f - dvec.T
    sol_f = float(np.linalg.norm(b_f, axis=0).mean())
    res_f = float(np.linalg.norm(resid_f, axis=0).mean())

    # Heurystyka kolana: maksymalna krzywizna w skali log-log (Menger).
    lx, ly = np.log10(res_norms), np.log10(sol_norms)
    curvature = np.full(len(lam_grid), np.nan)
    for i in range(1, len(lam_grid) - 1):
        x1, y1 = lx[i - 1], ly[i - 1]
        x2, y2 = lx[i], ly[i]
        x3, y3 = lx[i + 1], ly[i + 1]
        a = np.hypot(x2 - x1, y2 - y1)
        b_ = np.hypot(x3 - x2, y3 - y2)
        c = np.hypot(x3 - x1, y3 - y1)
        area2 = abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        curvature[i] = 0.0 if a * b_ * c == 0 else 2 * area2 / (a * b_ * c)
    knee_idx = int(np.nanargmax(curvature))
    knee_lambda = float(lam_grid[knee_idx])
    # Czy λ finalne jest "blisko kolana" (w obrębie czynnika 10)?
    near_knee = bool(0.1 <= lam_final / knee_lambda <= 10.0)

    out["l_curve_bwtr"] = {
        "lambda_grid": lam_grid.tolist(),
        "solution_norm": sol_norms.tolist(),
        "residual_norm": res_norms.tolist(),
        "lambda_final": lam_final,
        "final_point": {"residual_norm": res_f, "solution_norm": sol_f},
        "knee_lambda_estimate": knee_lambda,
        "final_near_knee": near_knee,
    }

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(res_norms, sol_norms, "o-", color="#4C72B0", label="krzywa L (walidacja)")
    ax.plot(res_f, sol_f, "*", color="#C44E52", markersize=18,
            label=f"λ finalne = {lam_final:.2f}")
    ax.plot(res_norms[knee_idx], sol_norms[knee_idx], "s", color="#55A868",
            markersize=10, label=f"kolano ≈ λ={knee_lambda:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("‖J·b − Δm‖₂ (norma residuum)")
    ax.set_ylabel("‖b‖₂ (norma rozwiązania)")
    ax.set_title("Krzywa L doboru λ w BWTR")
    ax.legend(); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(LCURVE_PNG, dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ----------------------------------------------------------------------- #
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nZapisano: {OUT_JSON.name}, {CONF_PNG.name}, {ENTROPY_PNG.name}, {LCURVE_PNG.name}")
    print("\n=== PODSUMOWANIE ===")
    print("Wilcoxon (all):", out["wilcoxon_bwtr_vs_curi"]["all_phantom_classes"])
    print("Detekcja liczby (acc):", {m: out["phantom_count_confusion"]["methods"][m]["count_accuracy"] for m in ("CURI", "BWTR", "Tikhonow")})
    print("Entropia:", {m: round(ent[m]["mean"], 3) for m in ("CURI", "Tikhonow", "BWTR", "GT")})
    print("Czasy [ms]:", {m: round(timing[m]["ms_per_sample_mean"], 3) for m in timing})
    print("L-curve: λ_final near knee =", near_knee, "| knee≈", round(knee_lambda, 2))


if __name__ == "__main__":
    main()
