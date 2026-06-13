"""
Komplet figur prezentacyjnych metody MLP — do notebooka (§13/§10/§11) i raportu.

Wszystko z cache (historia treningu, CSV ablacji, CSV benchmarku); jedyne
przeliczenie to predykcje pojedynczych próbek do galerii jakościowej
(metryki NIE są przeliczane — agregaty pochodzą z zamrożonych CSV).

Styl spójny z resztą notebooka: czysty matplotlib (paleta domyślna),
grid alpha 0.3, polskie podpisy, zapis 150 DPI.

Wyjście: experiments/neural/figures/fig_mlp_*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.data.splits import stratified_split
from ust_toolbox.evaluation.metrics import iou_per_sample
from ust_toolbox.physics.sensitivity_matrix import load_chosen_S
from ust_toolbox.preprocessing.null_measurement import estimate_null_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.reconstructors.bwtr import BWTRReconstructor
from ust_toolbox.reconstructors.curi import CURIReconstructor
from ust_toolbox.reconstructors.neural import MLPReconstructor
from ust_toolbox.reconstructors.tikhonov import TikhonovReconstructor

ROOT = Path(__file__).resolve().parents[2]
NEURAL_DIR = Path(__file__).resolve().parent
FIG_DIR = NEURAL_DIR / "figures"
RANDOM_STATE = 42

plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

METHOD_ORDER = ["Dummy", "Tikhonow", "CURI", "BWTR", "MLP"]
METHOD_COLORS = {
    "Dummy": "tab:gray", "Tikhonow": "tab:red", "CURI": "tab:orange",
    "BWTR": "tab:blue", "MLP": "tab:green",
}


# ---------------------------------------------------------------------- #
# 1.1 Schemat architektury                                                #
# ---------------------------------------------------------------------- #

def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, color, lines, fontsize=9):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06",
            facecolor=color, edgecolor="black", linewidth=1.0, alpha=0.88,
        ))
        ax.text(x + w / 2, y + h / 2, "\n".join(lines), ha="center", va="center",
                fontsize=fontsize)

    def arrow(x0, x1, y, label=None):
        ax.add_patch(FancyArrowPatch(
            (x0, y), (x1, y), arrowstyle="-|>", mutation_scale=16,
            linewidth=1.4, color="black",
        ))
        if label:
            ax.text((x0 + x1) / 2, y + 0.16, label, ha="center", va="bottom",
                    fontsize=7.5, color="dimgray")

    y0, h = 1.25, 1.7
    box(0.15, y0, 1.65, h, "#dbe9f6",
        ["WEJŚCIE", "wektor Δm", "(górny trójkąt)", "210 cech", "z-score (μ,σ z train)"], 8.5)
    arrow(1.92, 2.42, y0 + h / 2)
    box(2.45, y0, 1.95, h, "#cfe3cf",
        ["Linear 210→512", "BatchNorm", "ReLU", "Dropout 0.3", "108 544 par."], 8.5)
    arrow(4.52, 5.02, y0 + h / 2)
    box(5.05, y0, 1.95, h, "#cfe3cf",
        ["Linear 512→1024", "BatchNorm", "ReLU", "Dropout 0.3", "527 360 par."], 8.5)
    arrow(7.12, 7.62, y0 + h / 2)
    box(7.65, y0, 1.95, h, "#f6e3c5",
        ["Linear 1024→4096", "(logity pikseli)", "bias init = −4.0", "4 198 400 par."], 8.5)
    arrow(9.72, 10.22, y0 + h / 2)
    ax.text(9.97, y0 + h / 2 + 0.34, "sigmoid", ha="center", fontsize=7.5,
            color="dimgray")
    box(10.25, y0 + 1.0, 2.45, 0.8, "#e8d8ef",
        ["mapa prawdopodobieństw", "64×64 ∈ [0,1]  (tryb raw)"], 8.5)
    box(10.25, y0 - 0.25, 2.45, 0.8, "#e8d8ef",
        ["maska binarna 64×64", "(tryb segmented)"], 8.5)
    ax.add_patch(FancyArrowPatch(
        (11.475, y0 + 0.93), (11.475, y0 + 0.62), arrowstyle="-|>",
        mutation_scale=13, linewidth=1.2, color="black",
    ))
    ax.text(11.62, y0 + 0.775, "próg 0.30", fontsize=7.5, color="dimgray", va="center")

    ax.text(6.5, 3.85,
            "Architektura sieci MLP (wektor→obraz) — 4 834 816 parametrów",
            ha="center", fontsize=12, fontweight="bold")
    ax.text(6.5, 0.32,
            "sigmoid(−4.0) ≈ 0.018 ≈ a priori gęstość wtrąceń (1.99% pikseli) — "
            "inicjalizacja biasu wyjścia zapobiega startowi od predykcji 0.5",
            ha="center", fontsize=8, style="italic", color="dimgray")
    fig.savefig(FIG_DIR / "fig_mlp_architecture.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 1.2 Krzywe uczenia                                                      #
# ---------------------------------------------------------------------- #

def fig_learning_curves() -> None:
    hist = json.loads((NEURAL_DIR / "mlp_final_history.json").read_text(encoding="utf-8"))
    train = np.array(hist["train_loss"])
    val = np.array(hist["val_loss"])
    best = hist["best_epoch"]
    epochs = np.arange(len(train))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    ax = axes[0]
    ax.plot(epochs, train, label="strata treningowa (BCE)", color="tab:blue")
    ax.plot(epochs, val, label="strata walidacyjna (próbki z wtrąceniami)",
            color="tab:orange")
    ax.axvline(best, color="tab:green", ls="--", lw=1.2,
               label=f"najlepsza epoka ({best})")
    ax.axvspan(best, len(train) - 1, color="gray", alpha=0.12)
    ax.text(0.985, 0.55, "okno\npatience=20\n(early stopping)", ha="right",
            va="center", fontsize=8, color="dimgray", transform=ax.transAxes)
    ax.set_xlabel("Epoka"); ax.set_ylabel("Strata BCE")
    ax.set_yscale("log")
    ax.set_title("Straty treningowa i walidacyjna")
    ax.legend(fontsize=8.5)

    ax = axes[1]
    ratio = val / train
    ax.plot(epochs, ratio, color="tab:purple")
    ax.axvline(best, color="tab:green", ls="--", lw=1.2,
               label=f"najlepsza epoka ({best})")
    ax.axhline(ratio[best], color="tab:purple", ls=":", lw=1.0,
               label=f"rozjazd w najlepszej epoce: {ratio[best]:.2f}")
    ax.set_xlabel("Epoka"); ax.set_ylabel("strata wal. / strata tren.")
    ax.set_title("Rozjazd train/val — kontrolowane przeuczenie")
    ax.legend(fontsize=8.5, loc="lower right")
    fig.suptitle("Przebieg uczenia finalnego modelu MLP", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_mlp_learning_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 1.3 Ablacje (2×2)                                                       #
# ---------------------------------------------------------------------- #

def fig_ablations() -> None:
    lr = pd.read_csv(NEURAL_DIR / "ablation_mlp_lr.csv")
    dr = pd.read_csv(NEURAL_DIR / "ablation_mlp_dropout.csv")
    ar = pd.read_csv(NEURAL_DIR / "ablation_mlp_architecture.csv")
    pw = pd.read_csv(NEURAL_DIR / "ablation_mlp_pos_weight.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))

    # (a) learning rate
    ax = axes[0, 0]
    ax.semilogx(lr["lr"], lr["iou_positives"], "o-", color="tab:blue")
    ax.scatter([3e-4], lr.loc[lr["lr"] == 3e-4, "iou_positives"],
               s=130, facecolor="none", edgecolor="tab:green", linewidth=2.2,
               zorder=5, label="wybrane: 3·10⁻⁴")
    ax.set_xlabel("learning rate"); ax.set_ylabel("IoU (próbki z wtrąceniami, val)")
    ax.set_title("(a) Learning rate — optimum 3·10⁻⁴")
    ax.legend(fontsize=8.5)

    # (b) architektura
    ax = axes[0, 1]
    labels = ["[512,1024,\n2048,1024]\n9.04M", "[256,512,512]\n2.55M", "[512,1024]\n4.83M"]
    x = np.arange(3)
    bars = ax.bar(x, ar["iou_positives"], 0.55, color="tab:blue", alpha=0.85)
    bars[2].set_color("tab:green")
    ax2 = ax.twinx()
    ax2.plot(x, ar["overfit_ratio"], "D--", color="tab:red", label="rozjazd val/train")
    ax2.set_ylabel("rozjazd val/train", color="tab:red")
    ax2.tick_params(axis="y", colors="tab:red")
    ax2.grid(False)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.85, 1.0)
    ax.set_ylabel("IoU (próbki z wtrąceniami, val)")
    ax.set_title("(b) Architektura — płytsza [512,1024] wygrywa")
    ax2.legend(fontsize=8.5, loc="upper left")

    # (c) pos_weight
    ax = axes[1, 0]
    pw_x = [1.0, 25.0, 49.22, 100.0]
    ax.plot(pw_x, pw["iou_positives"], "o-", color="tab:blue")
    ax.scatter([1.0], [pw["iou_positives"].iloc[0]], s=130, facecolor="none",
               edgecolor="tab:green", linewidth=2.2, zorder=5, label="wybrane: 1.0")
    ax.axvline(49.22, color="tab:red", ls=":", lw=1.4)
    ax.text(49.22, pw["iou_positives"].min() + 0.002, " heurystyka z gęstości\n (49.2) — suboptymalna",
            fontsize=8, color="tab:red")
    ax.set_xlabel("pos_weight"); ax.set_ylabel("IoU (próbki z wtrąceniami, val)")
    ax.set_title("(c) pos_weight — czyste BCE (1.0) najlepsze")
    ax.legend(fontsize=8.5)

    # (d) dropout
    ax = axes[1, 1]
    ax.plot(dr["dropout"], dr["iou_positives"], "o-", color="tab:blue", label="IoU")
    ax2 = ax.twinx()
    ax2.plot(dr["dropout"], dr["overfit_ratio"], "D--", color="tab:red",
             label="rozjazd val/train")
    ax2.set_ylabel("rozjazd val/train", color="tab:red")
    ax2.tick_params(axis="y", colors="tab:red")
    ax2.grid(False)
    ax.set_xlabel("dropout"); ax.set_ylabel("IoU (próbki z wtrąceniami, val)")
    ax.set_title("(d) Dropout — kompromis IoU vs przeuczenie")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="center right")

    fig.suptitle("Ablacje hiperparametrów MLP (walidacja; jedna zmienna naraz, "
                 "baza: lr=10⁻³, [512,1024,2048,1024], pos_weight=49.2, dropout=0.3)",
                 fontsize=11.5)
    fig.text(0.5, 0.005,
             "Uwaga (d): strata treningowa rejestrowana z aktywnym dropoutem — rozjazd "
             "między wartościami dropoutu jest częściowo zaniżony przy większym dropoucie; "
             "dropout rozstrzygnięto w jawnej kombinacji finalnej.",
             ha="center", fontsize=8, style="italic", color="dimgray")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG_DIR / "fig_mlp_ablations.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 1.4 Krzywa progu segmentacji                                            #
# ---------------------------------------------------------------------- #

def fig_threshold() -> None:
    df = pd.read_csv(NEURAL_DIR / "ablation_mlp_threshold_curve.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(df["threshold"], df["iou_positives"], "o-", color="tab:blue")
    ax.axvspan(0.10, 0.40, color="tab:green", alpha=0.12, label="plateau 0.10–0.40")
    best = df.loc[df["iou_positives"].idxmax()]
    ax.axvline(best["threshold"], color="tab:green", ls="--",
               label=f"wybrane: {best['threshold']:.2f} (IoU={best['iou_positives']:.3f})")
    ax.annotate("urwisko > 0.8\n(utrata detekcji)", xy=(0.93, df["iou_positives"].iloc[-1]),
                xytext=(0.62, 0.76), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", lw=1.0))
    ax.set_xlabel("Próg segmentacji")
    ax.set_ylabel("IoU (próbki z wtrąceniami, walidacja)")
    ax.set_title("Dobór progu segmentacji MLP — niewrażliwość wyboru (płaskie plateau)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_mlp_threshold.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 1.5 Porównanie 5 metod                                                  #
# ---------------------------------------------------------------------- #

def fig_benchmark() -> None:
    df = pd.read_csv(NEURAL_DIR / "benchmark_test_5methods.csv")
    extra = pd.read_csv(NEURAL_DIR / "benchmark_test_extra_metrics.csv")
    extra = extra.set_index("method").loc[METHOD_ORDER].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), width_ratios=[1, 1.5])

    ax = axes[0]
    colors = [METHOD_COLORS[m] for m in METHOD_ORDER]
    bars = ax.barh(METHOD_ORDER, extra["iou_positives"], color=colors, alpha=0.9)
    for b, v in zip(bars, extra["iou_positives"]):
        ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=9)
    ax.set_xlim(0, 1.09)
    ax.set_xlabel("IoU (próbki z wtrąceniami)")
    ax.set_title("(a) Agregat — próbki z wtrąceniami (n=587)")

    ax = axes[1]
    classes = ["0", "1", "2", "3"]
    width = 0.16
    x = np.arange(len(classes))
    for j, m in enumerate(METHOD_ORDER):
        vals = [
            float(df[(df.method == m) & (df.n_phantoms_class.astype(str) == c)].iou.iloc[0])
            for c in classes
        ]
        ax.bar(x + (j - 2) * width, vals, width, label=m, color=METHOD_COLORS[m], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"klasa {c}\n(n={n})" for c, n in zip(classes, (54, 11, 426, 150))])
    ax.set_ylabel("IoU")
    ax.set_title("(b) Per klasa fantomów (uwaga: na klasie 0 metody klasyczne mają IoU=0)")
    ax.legend(fontsize=8.5, ncol=2)

    fig.suptitle("Porównanie metod rekonstrukcji — IoU na zbiorze testowym (641 próbek)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_benchmark_5methods.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 1.6 Galeria jakościowa 5 metod                                          #
# ---------------------------------------------------------------------- #

def fig_gallery() -> None:
    ds = USTDataset(data_dir=ROOT / "data")
    n_ph = ds.n_phantoms
    tr, va, te = stratified_split(n_ph, random_state=RANDOM_STATE)
    M_te, I_te, n_ph_te = ds.measurements[te], ds.masks[te], n_ph[te]

    data0_train = ds.measurements[tr][n_ph[tr] == 0]
    m_null = estimate_null_measurement(preprocess_measurements(data0_train))
    S, _ = load_chosen_S(ROOT / "experiments" / "chosen_S_config.json")

    mlp = MLPReconstructor.load(NEURAL_DIR / "mlp_final.pt")
    curi = CURIReconstructor(S=S, m_null=m_null, use_postprocessing=True)
    tikh = TikhonovReconstructor(S=S, m_null=m_null, target_cond=100.0)
    bwtr = BWTRReconstructor(S=S, m_null=m_null, block_size=8, n_coefficients=3,
                             target_cond=100.0)
    for rec in (curi, tikh, bwtr):
        rec.fit(ds.measurements[tr], ds.masks[tr], ds.measurements[va], ds.masks[va])

    # Dobór próbek: mediana IoU MLP w klasach 1/2/3 (reprezentatywne)
    # + najtrudniejsza z klasy 2 (stykające się fantomy).
    seg_all = mlp.predict_batch(M_te, mode="segmented").astype(np.float64)
    iou_all = iou_per_sample(I_te, seg_all)
    picks: list[int] = []
    for c in (1, 2, 3):
        idx_c = np.where(n_ph_te == c)[0]
        picks.append(int(idx_c[np.argsort(np.abs(iou_all[idx_c] - np.median(iou_all[idx_c])))[0]]))
    idx_c2 = np.where(n_ph_te == 2)[0]
    picks.append(int(idx_c2[np.argmin(iou_all[idx_c2])]))
    row_labels = ["klasa 1\n(typowa)", "klasa 2\n(typowa)", "klasa 3\n(typowa)",
                  "klasa 2\n(trudna)"]

    M_pick = M_te[picks]
    preds = {
        "CURI (segmented)": curi.predict_batch(M_pick, mode="segmented"),
        "Tikhonow (raw)": tikh.predict_batch(M_pick, mode="raw"),
        "BWTR (segmented)": bwtr.predict_batch(M_pick, mode="segmented"),
        "MLP (segmented)": mlp.predict_batch(M_pick, mode="segmented"),
    }

    fig, axes = plt.subplots(4, 5, figsize=(13, 10.6))
    cols = ["GT"] + list(preds.keys())
    for cidx, t in enumerate(cols):
        axes[0, cidx].set_title(t, fontsize=11)
    for r, ti in enumerate(picks):
        imgs = [I_te[ti]] + [preds[k][r] for k in preds]
        for cidx, img in enumerate(imgs):
            cmap = "hot" if "raw" in cols[cidx] else "gray"
            axes[r, cidx].imshow(img, cmap=cmap, vmin=0, vmax=1)
            axes[r, cidx].set_xticks([]); axes[r, cidx].set_yticks([])
        axes[r, 0].set_ylabel(row_labels[r], fontsize=9)
        for cidx, name in ((1, "CURI (segmented)"), (3, "BWTR (segmented)"),
                           (4, "MLP (segmented)")):
            v = iou_per_sample(I_te[ti], preds[name][r].astype(np.float64))[0]
            axes[r, cidx].text(2, 60, f"IoU={v:.2f}", color="lime", fontsize=9,
                               bbox=dict(facecolor="black", alpha=0.6))
    fig.suptitle("Porównanie jakościowe rekonstrukcji — próbki testowe "
                 "(GT | CURI | Tikhonow | BWTR | MLP)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_gallery_5methods.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_honesty_galleries() -> None:
    """Galerie weryfikacji uczciwości w palecie gray/hot (spójnej z resztą
    notebooka): najtrudniejsze próbki testowe + test prioru finalnego MLP.
    Treść identyczna z komórkami §13.5a/§13.5b notebooka."""
    ds = USTDataset(data_dir=ROOT / "data")
    n_ph = ds.n_phantoms
    tr, va, te = stratified_split(n_ph, random_state=RANDOM_STATE)
    M_te, I_te, n_ph_te = ds.measurements[te], ds.masks[te], n_ph[te]
    data0_train = ds.measurements[tr][n_ph[tr] == 0]
    m_null = estimate_null_measurement(preprocess_measurements(data0_train))
    S, _ = load_chosen_S(ROOT / "experiments" / "chosen_S_config.json")

    mlp = MLPReconstructor.load(NEURAL_DIR / "mlp_final.pt")
    bwtr = BWTRReconstructor(S=S, m_null=m_null, block_size=8, n_coefficients=3,
                             target_cond=100.0)
    bwtr.fit(ds.measurements[tr], ds.masks[tr], ds.measurements[va], ds.masks[va])

    seg = mlp.predict_batch(M_te, mode="segmented").astype(np.float64)
    raw = mlp.predict_batch(M_te, mode="raw")
    pos = I_te.sum(axis=(1, 2)) > 0
    pos_idx = np.where(pos)[0]
    iou_v = iou_per_sample(I_te[pos], seg[pos])
    order = np.argsort(iou_v)
    hardest = pos_idx[order[:6]]
    bwtr_seg_hard = bwtr.predict_batch(M_te[hardest], mode="segmented")

    fig, axes = plt.subplots(6, 4, figsize=(11, 16))
    cols = ["GT", "MLP raw", "MLP segmented", "BWTR segmented"]
    for r, ti in enumerate(hardest):
        for c, img in enumerate([I_te[ti], raw[ti], seg[ti], bwtr_seg_hard[r]]):
            axes[r, c].imshow(img, cmap="hot" if c == 1 else "gray", vmin=0, vmax=1)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(cols[c], fontsize=11)
        axes[r, 0].set_ylabel(f"klasa {n_ph_te[ti]}\nIoU={iou_v[order[r]]:.2f}", fontsize=9)
    fig.suptitle("Najtrudniejsze próbki testowe dla finalnego MLP", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_mlp_hard_cases.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    from ust_toolbox.preprocessing.delta import flatten_measurement
    triu = np.triu_indices(21, k=1)

    def unflatten(vec: np.ndarray) -> np.ndarray:
        d = np.zeros((21, 21)); d[triu] = vec; d[(triu[1], triu[0])] = vec
        return mlp.m_null + d

    rng = np.random.default_rng(RANDOM_STATE)
    delta_te = flatten_measurement(preprocess_measurements(M_te) - mlp.m_null)
    sigma_f = delta_te.std(axis=0)
    cls3 = pos_idx[n_ph_te[pos_idx] == 3]
    iou_c3 = iou_v[np.isin(pos_idx, cls3)]
    ref = int(cls3[np.argsort(np.abs(iou_c3 - np.median(iou_c3)))[0]])
    d_ref = flatten_measurement(preprocess_measurements(M_te[ref]) - mlp.m_null)

    degen = {
        "m_NULL (pusty sygnał)": unflatten(np.zeros(210)),
        "szum o amplitudzie Δm": unflatten(rng.normal(0.0, sigma_f)),
        "szum 2× amplituda": unflatten(rng.normal(0.0, 2.0 * sigma_f)),
        "permutacja cech": unflatten(rng.permutation(d_ref)),
        "próbka ref. ×1": unflatten(d_ref),
        "sygnał ×0.5": unflatten(0.5 * d_ref),
        "sygnał ×2": unflatten(2.0 * d_ref),
    }
    fig, axes = plt.subplots(2, len(degen) + 1, figsize=(22, 6))
    axes[0, 0].imshow(I_te[ref], cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("GT próbki ref.", fontsize=9)
    axes[0, 0].axis("off"); axes[1, 0].axis("off")
    for c, (name, M_deg) in enumerate(degen.items(), start=1):
        r_map = mlp.predict(M_deg, mode="raw")
        s_map = mlp.predict(M_deg, mode="segmented")
        axes[0, c].imshow(r_map, cmap="hot", vmin=0, vmax=1)
        axes[0, c].set_title(f"{name}\n(seg: {int(s_map.sum())} px)", fontsize=8.5)
        axes[1, c].imshow(s_map, cmap="gray", vmin=0, vmax=1)
        axes[0, c].axis("off"); axes[1, c].axis("off")
    fig.suptitle("Test prioru finalnego MLP — wejścia degeneracyjne "
                 "(góra: raw, dół: segmented)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_mlp_prior_tests.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    print("1.1 schemat architektury..."); fig_architecture()
    print("1.2 krzywe uczenia..."); fig_learning_curves()
    print("1.3 ablacje..."); fig_ablations()
    print("1.4 krzywa progu..."); fig_threshold()
    print("1.5 benchmark 5 metod..."); fig_benchmark()
    print("1.6 galeria jakosciowa..."); fig_gallery()
    print("1.7 galerie uczciwosci (gray/hot)..."); fig_honesty_galleries()
    print("Gotowe:", sorted(p.name for p in FIG_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
