"""
Generator notebooka eksperymenty.ipynb.

Pisany jako skrypt, by można było odtworzyć notebook deterministycznie
i utrzymywać razem z kodem (kontroler wersji widzi diff w skrypcie, nie w JSON).
Uruchom: python notebooks/_build_notebook.py
"""
from __future__ import annotations

import re
from pathlib import Path

import nbformat as nbf

NB_PATH = Path(__file__).resolve().parent / "eksperymenty.ipynb"


def md(text: str) -> dict:
    return nbf.v4.new_markdown_cell(text)


def code(src: str) -> dict:
    return nbf.v4.new_code_cell(src)


CELLS: list[dict] = []

# ====================================================================== §0
CELLS.append(md(r"""# Rekonstrukcja tomogramów UST — eksperymenty

**Projekt 1, kurs SIB 506 53 05**
**Zespół:** trójka studentów
**Data:** 2026-05-26

## Abstract

Rekonstrukcja tomogramów ultradźwiękowych z zaszumionych pomiarów ToF
(21-czujnikowa sonda na okręgu, dane 4272 próbek). Implementacja i porównanie
trzech metod klasycznych: **CURI** (baseline, Wykład 2), **Tikhonow bezpośredni**
(negative baseline) i **BWTR** (metoda główna, Wykład 3 — autorska metoda
prowadzącego, kompresja DCT blokowa + regularyzacja Tikhonowa w przestrzeni
współczynników) oraz czwartej metody — **MLP** (sieć gęsta uczona nadzorowanie
mapowania Δm→obraz, §13). Notebook prezentuje pełen pipeline: ładowanie
i preprocessing danych, kalibrację geometrii sondy (MDS), cztery implementacje,
ablacje BWTR i MLP oraz ostateczną ewaluację na zbiorze testowym 641 próbek.

**Kluczowe wyniki** (przedstawione w sekcjach §10 i §13):
- MLP IoU 0.973 (próbki z wtrąceniami) — wykorzystuje prior kształtu z danych,
  redukując problem do detekcji + lokalizacji; Wilcoxon vs BWTR p≈8·10⁻⁹⁸
- BWTR IoU 0.244 vs CURI 0.240 vs Tikhonow 0.019 (Dummy 0.013) — metody
  klasyczne rozwiązują pełny problem odwrotny bez założeń o kształcie
- BWTR pobił CURI w klasie 1 i 2 fantomów, CURI minimalnie wygrywa w klasie 3
- Forward model plateauje na korelacji 0.53 (uzasadnione fizycznie — reżim
  bliskiego pola: λ_fali ≈ 4·d_fantomu)"""))

CELLS.append(code(r"""# Instalacja pakietu w trybie edytowalnym (jednorazowo)
# !pip install -e .. --quiet"""))

CELLS.append(code(r"""# Importy i globalne ustawienia.
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, gaussian_laplace

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.data.splits import stratified_split, class_distribution
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.preprocessing.null_measurement import (
    estimate_null_measurement, estimate_noise_std,
)
from ust_toolbox.preprocessing.delta import flatten_measurement
from ust_toolbox.physics.geometry import ProbeGeometry
from ust_toolbox.physics.sensitivity_matrix import (
    build_sensitivity_matrix, validate_forward_model, load_chosen_S,
)
from ust_toolbox.reconstructors.curi import CURIReconstructor
from ust_toolbox.reconstructors.tikhonov import TikhonovReconstructor
from ust_toolbox.reconstructors.bwtr import BWTRReconstructor
from ust_toolbox.reconstructors.neural import MLPReconstructor
from ust_toolbox.reconstructors.bwtr_dct import (
    dct_block_compress, dct_block_decompress,
    build_compression_matrix, build_decompression_matrix,
)
from ust_toolbox.evaluation.metrics import iou, dice, compute_all_metrics
from ust_toolbox.evaluation.benchmark import run_benchmark, benchmark_summary_table

# Globalne ustawienia.
FORCE_RECOMPUTE = False  # ustaw True, by przeliczyć wszystko od zera (~25 min)
DATA_DIR = Path("../data")
EXPERIMENTS_DIR = Path("../experiments")
NEURAL_DIR = EXPERIMENTS_DIR / "neural"  # cache metody sieciowej MLP (§10, §13)
RANDOM_STATE = 42

plt.rcParams["figure.dpi"] = 100
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

print(f"FORCE_RECOMPUTE = {FORCE_RECOMPUTE}")
print(f"DATA_DIR = {DATA_DIR.resolve()}")
print(f"EXPERIMENTS_DIR = {EXPERIMENTS_DIR.resolve()}")"""))

# ====================================================================== §1
CELLS.append(md(r"""## §1. Wprowadzenie i kontekst

### 1.1 Problem rekonstrukcji UST

Tomografia ultradźwiękowa (UST) z **sondą okrężną** zawiera N czujników na obwodzie.
Każdy czujnik nadaje sygnał, pozostałe go odbierają — pomiarem jest macierz
czasów przelotu fali ToF (Time-of-Flight). Z obecności obiektów (fantomów)
o innej prędkości dźwięku ToF się zmienia: Δm = M - m_NULL.

**Problem odwrotny**: z 210 niezależnych pomiarów ToF (górny trójkąt 21×21)
odtworzyć obraz 64×64 (4096 niewiadomych). Stosunek: **20× niedookreślenie**.

### 1.2 Mapa drogowa notebooka

__TOC_PLACEHOLDER__"""))

CELLS.append(md(r"""### 1.3 Cele projektu

1. **Implementacja od zera** trzech metod klasycznych bez korzystania z gotowych
   bibliotek inwersyjnych (ASTRA, EIDORS, TIGRE) — zgodnie z duchem kursu — oraz
   czwartej metody sieciowej (MLP) jako rozszerzenia porównawczego.
2. **Uczciwe porównanie** czterech metod na tych samych splitach i tych samych
   macierzach S (jeden plik `chosen_S_config.json` — jedno źródło prawdy); MLP
   strojony wyłącznie na walidacji, oceniany na tym samym teście co reszta.
3. **Identyfikacja mocnych i słabych stron** każdej metody. Tikhonow celowo
   zostawiony jako *negative result*, by pokazać dlaczego BWTR jest potrzebny;
   MLP pokazuje, ile daje uczenie nadzorowane przy regularnej strukturze danych."""))

# ====================================================================== §2
CELLS.append(md(r"""## §2. Dane: wczytanie i eksploracja"""))

CELLS.append(code(r"""# §2.1 Wczytanie datasetu.
dataset = USTDataset(data_dir=DATA_DIR)
s = dataset.summary()
print(f"Łącznie: {s['n_total']} próbek")
print(f"Per klasa: {s['n_per_class']}")
print(f"Zakres ToF (surowy): [{s['measurement_range'][0]:.1f}, {s['measurement_range'][1]:.1f}] ms")
print(f"Średnia liczba pikseli maski per klasa: {s['mask_pixels_per_class']}")"""))

CELLS.append(md(r"""### 2.2 Format danych

Każda klasa (Data0/1/2/3) ma dwa pliki CSV:
- `Data{n}im.csv` — sklejone obrazy 64×64 (macierz 64×(64·K))
- `Data{n}meas.csv` — sklejone macierze pomiarowe 21×21 (macierz 21×(21·K))

Klasy odpowiadają liczbie fantomów (obiektów) w sondzie:
- **Data0** (361 próbek): pusta sonda — używane do estymacji m_NULL
- **Data1** (77): jeden fantom — najtrudniejszy przypadek (najsłabszy sygnał)
- **Data2** (2835): dwa fantomy — większość datasetu
- **Data3** (999): trzy fantomy

Dataset jest silnie **niezbalansowany**, dlatego stosujemy stratyfikowany split (sekcja §5)."""))

CELLS.append(code(r"""# §2.3 Dystrybucja klas + statystyki ToF.
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

counts = [s['n_per_class'][k] for k in range(4)]
axes[0].bar(['Data0\n(puste)', 'Data1\n(1 fantom)', 'Data2\n(2 fantomy)', 'Data3\n(3 fantomy)'],
            counts, color=['gray', 'tab:blue', 'tab:orange', 'tab:green'])
for i, v in enumerate(counts):
    axes[0].text(i, v + 50, str(v), ha='center', fontsize=11)
axes[0].set_ylabel("liczba próbek")
axes[0].set_title(f"Dystrybucja klas (łącznie {sum(counts)})")

# Stat ToF
M_raw = dataset.measurements
stats_rows = []
for n in range(4):
    m = M_raw[dataset.n_phantoms == n]
    iu = np.triu_indices(21, k=1)
    vals = m[:, iu[0], iu[1]]
    stats_rows.append({
        'klasa': n, 'mean': vals.mean(), 'std': vals.std(),
        'min': vals.min(), 'max': vals.max(), 'n_outliers>300': int((vals > 300).sum()),
    })
df_stats = pd.DataFrame(stats_rows)

axes[1].axis('off')
tab = axes[1].table(cellText=df_stats.round(2).values,
                    colLabels=df_stats.columns,
                    loc='center', cellLoc='center')
tab.auto_set_font_size(False); tab.set_fontsize(10); tab.scale(1.0, 1.5)
axes[1].set_title("Statystyki ToF (górny trójkąt, ms)")

plt.tight_layout()
plt.show()"""))

CELLS.append(code(r"""# §2.4 Wizualizacja przykładowych masek — 3 z każdej klasy.
rng = np.random.default_rng(0)
fig, axes = plt.subplots(4, 3, figsize=(9, 12))
for cls in range(4):
    idx = np.where(dataset.n_phantoms == cls)[0]
    sample = rng.choice(idx, size=3, replace=False)
    for j, k in enumerate(sample):
        axes[cls, j].imshow(dataset.masks[k], cmap='gray', vmin=0, vmax=1)
        axes[cls, j].set_title(f"klasa={cls}, idx={k}", fontsize=10)
        axes[cls, j].set_xticks([]); axes[cls, j].set_yticks([])
fig.suptitle("Przykładowe maski GT (binarne 64×64)", fontsize=12, y=1.001)
plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""### 2.5 Analiza outlierów ToF

Surowy zakres ToF: **0 do 32021 ms** — fizycznie niemożliwe (oczekiwane <200 ms
dla wody, sondy ~30 px rozmiaru). Wartość 32021 ≈ 2¹⁵ sugeruje **przepełnienie
rejestru** w elektronice akwizycji.

**Strategia preprocessingu** (jednolita dla wszystkich metod, dla uczciwego porównania):
1. **Imputacja symetryczna**: jeśli `M[A,B] > 300` ms i `M[B,A] ≤ 300` ms,
   to `M[A,B] := M[B,A]` (zasada wzajemności fali w jednorodnym ośrodku).
2. **Clip fallback**: pozostałe wartości > 300 ms są obcinane do 300.

Łącznie obsłużono **868 wartości** outlierowych w całym datasecie."""))

CELLS.append(code(r"""# §2.6 Histogram ToF przed i po preprocessingu.
M_clean = preprocess_measurements(dataset.measurements)
iu = np.triu_indices(21, k=1)
raw_vals = dataset.measurements[:, iu[0], iu[1]].ravel()
clean_vals = M_clean[:, iu[0], iu[1]].ravel()

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].hist(raw_vals, bins=80, color='tab:red', log=True)
axes[0].set_xlabel("ToF [ms]"); axes[0].set_ylabel("liczność (log)")
axes[0].set_title(f"Surowe ToF: zakres [0, {int(raw_vals.max())}]")
axes[0].axvline(300, color='black', linestyle='--', label='próg 300 ms')
axes[0].legend()

axes[1].hist(clean_vals, bins=80, color='tab:blue')
axes[1].set_xlabel("ToF [ms]"); axes[1].set_ylabel("liczność")
axes[1].set_title(f"Po preprocessingu: zakres [{clean_vals.min():.1f}, {clean_vals.max():.1f}]")

plt.tight_layout()
plt.show()
print(f"Liczba outlierów (>300 ms) w surowych: {int((raw_vals > 300).sum())}")"""))

# ====================================================================== §3
CELLS.append(md(r"""## §3. Preprocessing i pomiar referencyjny m_NULL"""))

CELLS.append(code(r"""# §3.1 Preprocessing — już wykonany w §2.6 jako `M_clean`.
print(f"M_clean.shape = {M_clean.shape}")
print(f"Zakres po preprocessingu: [{M_clean.min():.1f}, {M_clean.max():.1f}] ms")"""))

CELLS.append(code(r"""# §3.2 m_NULL — referencyjny pomiar pustej sondy.
data0_sel = dataset.n_phantoms == 0
m_null = estimate_null_measurement(M_clean[data0_sel])
noise_std = estimate_noise_std(M_clean[data0_sel])

iu = np.triu_indices(21, k=1)
print(f"m_NULL.shape = {m_null.shape}")
print(f"Średnia ToF w m_NULL (górny trójkąt): {m_null[iu].mean():.2f} ms")
print(f"Średni szum pomiarowy (std): {noise_std[iu].mean():.2f} ms")
print(f"Max szumu: {noise_std[iu].max():.2f} ms")"""))

CELLS.append(code(r"""# §3.3 Wizualizacja m_NULL i mapy szumu.
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
im0 = axes[0].imshow(m_null, cmap='viridis')
axes[0].set_title(f"m_NULL (średnia z {int(data0_sel.sum())} próbek Data0)\n"
                  f"struktura symetryczna, max ~{m_null.max():.0f} ms")
axes[0].set_xlabel("czujnik j"); axes[0].set_ylabel("czujnik i")
plt.colorbar(im0, ax=axes[0], label="ToF [ms]")

im1 = axes[1].imshow(noise_std, cmap='inferno')
axes[1].set_title(f"Szum pomiarowy σ per para czujników\nśr. {noise_std[iu].mean():.2f} ms")
plt.colorbar(im1, ax=axes[1], label="σ [ms]")

plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""### 3.4 Interpretacja

- **m_NULL** ma strukturę symetryczną: ToF rośnie wraz z odległością między czujnikami,
  bo czas przelotu fali w wodzie ≈ d/c. Maksimum (~190 ms) jest dla par czujników
  po przeciwnych stronach okręgu. Diagonala wynosi 0 (czujnik nie odbiera samego siebie).
- **Szum pomiarowy ≈ 0.95 ms** — bardzo mały w stosunku do średnich wartości
  (~120 ms). Dobry stosunek sygnał-szum dla samego m_NULL.
- Symetria m_NULL **nie jest doskonała** — różnice rzędu 2 ms, wynikają z asymetrii
  elektroniki (różne czasy przełączania nadajnik/odbiornik). Tej informacji NIE
  wykorzystujemy w forward modelu (ablacja D w §9 potwierdza decyzję)."""))

# ====================================================================== §4
CELLS.append(md(r"""## §4. Model fizyczny — macierz wrażliwości

### 4.1 Linearyzacja problemu prostego

Zakładamy że obecność fantomów (regiony o innej prędkości dźwięku) wprowadza
**addytywne odchylenie** od ToF w czystej wodzie. Linearyzowany model:

$$\Delta m_{ij} = \sum_{p} S_{(i,j),p} \cdot I_p$$

gdzie:
- $\Delta m_{ij}$ — różnica ToF dla pary czujników (i,j) względem m_NULL
- $I_p$ — wartość maski w pikselu p (0 lub 1)
- $S_{(i,j),p}$ — czułość pary (i,j) na piksel p (typowo długość promienia
  fali łączącego czujniki w pikselu p)

Spłaszczając pary do wektora (210 niezależnych dla symetrycznych): $\Delta m = S \cdot I$
gdzie $S \in \mathbb{R}^{210 \times 4096}$ — **macierz wrażliwości**.

Naiwna konstrukcja S: rasteryzacja linii prostych między pozycjami czujników na okręgu."""))

CELLS.append(code(r"""# §4.2 Naiwna geometria — czujnik 0 na wschodzie, numeracja CCW.
geometry_naive = ProbeGeometry()  # domyślne parametry
fig, ax = plt.subplots(figsize=(6, 6))
geometry_naive.visualize(ax=ax, title="Geometria naiwna (domyślna)")
plt.show()"""))

CELLS.append(code(r"""# §4.3 Naiwna macierz S + walidacja forward modelu na Data1.
S_naive = build_sensitivity_matrix(
    geometry_naive, width=2.0, smoothing_sigma=1.5, symmetric=True,
)
masks_1f = dataset.masks[dataset.n_phantoms == 1]
M_1f = M_clean[dataset.n_phantoms == 1]
res_naive = validate_forward_model(S_naive, masks_1f, M_1f, m_null, symmetric=True)
print(f"S_naive.shape = {S_naive.shape}")
print(f"Korelacja forward (naiwna geometria): {res_naive['correlation']:.4f}")
print(f"Próg akceptacji (literatura): 0.9")"""))

CELLS.append(md(r"""### 4.4 Diagnoza — geometria nie pasuje do danych

Korelacja **0.08** — praktycznie zero. To znaczy: forward model `S·I_m`
nie ma związku z obserwowanym Δm. Możliwe przyczyny:
1. Numeracja czujników w danych nie odpowiada naszemu założeniu „czujnik 0 na
   wschodzie, kolejne CCW".
2. Kierunek (CW vs CCW) jest przeciwny.
3. Model linii prostej jest zupełnie nieadekwatny.

Diagnostyka przez **MDS na m_NULL** — jeśli ToF pomiędzy czujnikami jest
proporcjonalne do odległości, MDS odzyska geometrię okręgu z dokładnością do
rotacji i odbicia."""))

CELLS.append(code(r"""# §4.5 MDS na m_NULL — auto-kalibracja geometrii (rdzeń metody wprost).
from sklearn.manifold import MDS

# Symetryzacja: ToF[A,B] ≈ ToF[B,A] z dokładnością do asymetrii elektroniki.
D = (m_null + m_null.T) / 2.0
np.fill_diagonal(D, 0.0)
D = np.clip(D, 0.0, None)

mds = MDS(n_components=2, dissimilarity='precomputed', random_state=RANDOM_STATE,
          n_init=10, normalized_stress='auto')
mds_xy = mds.fit_transform(D)
mds_xy = mds_xy - mds_xy.mean(axis=0)

# Indeksy posortowane po kącie wokół okręgu (CCW w przestrzeni MDS).
angles_mds = np.arctan2(mds_xy[:, 1], mds_xy[:, 0])
order_ccw = np.argsort(angles_mds)

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
axes[0].set_title("Naiwna geometria (czujnik 0 na wschodzie, CCW)")
pos_n = geometry_naive.sensor_positions
axes[0].scatter(pos_n[:, 1], pos_n[:, 0], c='red', s=60)
for i, (r, c) in enumerate(pos_n):
    axes[0].annotate(str(i), (c, r), xytext=(6, -2), textcoords='offset points', color='darkred')
axes[0].invert_yaxis(); axes[0].set_aspect('equal'); axes[0].set_xlim(-3, 65); axes[0].set_ylim(65, -3)

axes[1].set_title(f"MDS na m_NULL — kolejność CCW: {order_ccw.tolist()}")
axes[1].scatter(mds_xy[:, 0], mds_xy[:, 1], c='blue', s=60)
for i, (x, y) in enumerate(mds_xy):
    axes[1].annotate(str(i), (x, y), xytext=(6, -2), textcoords='offset points', color='darkblue')
axes[1].set_aspect('equal')
plt.tight_layout()
plt.show()
print(f"Kolejność indeksów wokół okręgu (CCW w MDS): {order_ccw.tolist()}")"""))

CELLS.append(md(r"""### 4.6 Wniosek — rotacja indeksów

MDS pokazuje że **czujniki są ułożone na okręgu** (std/mean promieni ≈ 2%), ale
numeracja w danych nie biegnie od „wschodu" — jest **rotowana o ~7 pozycji**
względem naszego założenia. Dodatkowo kierunek to **CW**, nie CCW.

**Rozwiązanie**: klasa `ProbeGeometry` z parametrami `angle_offset` i `direction`,
oraz konstruktor `from_calibration(m_null)`. Finalna geometria po grid-search
na forward correlation (16-krotna degeneracja MDS):

```
angle_offset = π (180°), direction = "CW"
```

Zapisana w `experiments/chosen_S_config.json` — jedno źródło prawdy dla wszystkich rekonstruktorów."""))

CELLS.append(code(r"""# §4.7 Skalibrowana geometria + nowa S.
S, geometry = load_chosen_S(EXPERIMENTS_DIR / "chosen_S_config.json")
print(f"angle_offset = {np.degrees(geometry.angle_offset):.1f}°, direction = {geometry.direction}")
print(f"S.shape = {S.shape}")

res_cal = validate_forward_model(S, masks_1f, M_1f, m_null, symmetric=True)
print(f"\nKorelacja forward (skalibrowana): {res_cal['correlation']:.4f}")
print(f"Poprawa względem naiwnej (0.08): +{res_cal['correlation']-res_naive['correlation']:.3f}")"""))

CELLS.append(md(r"""### 4.8 Plateau 0.53 — uczciwa interpretacja

Po pełnej kalibracji geometrii i sprawdzeniu wszystkich kształtów promienia
(width × smoothing_sigma × endpoint_boost — patrz `experiments/forward_validation.json`)
**korelacja saturuje na ~0.53**. To plateau ma fizyczne wytłumaczenie:

- Pomiary UST 40 kHz w wodzie → długość fali $\lambda ≈ 37$ mm
- Fantomy mają wielkość ~10 mm → reżim $d \approx \lambda/4$
- W tym reżimie **ray optics traci ważność** — dominuje **dyfrakcja**,
  fala omija mały obiekt zamiast się odbijać/zwalniać liniowo

Klasyczne metody (CURI, BWTR) korzystają z linearyzowanego modelu jako
**przybliżenia** — kompensują nieliniowości fizyczne przez postprocessing
(filtr LoG, regularyzacja, segmentacja adaptywna).

**Decyzja projektowa**: akceptujemy plateau, kontynuujemy z `chosen_S_config.json`."""))

CELLS.append(code(r"""# §4.9 Scatter S·I vs Δm dla 4 próbek Data1 — wizualizacja korelacji.
rng = np.random.default_rng(0)
sample_idx = rng.choice(len(masks_1f), 4, replace=False)
delta_obs = M_1f - m_null
S_predict = (dataset.masks[dataset.n_phantoms == 1].reshape(-1, 4096) @ S.T)
scale = (S_predict.ravel() * (delta_obs[:, *np.triu_indices(21, k=1)]).ravel()).sum() / (
    (S_predict ** 2).sum() + 1e-12
)
# Po skalowaniu, pred = scale*S_predict — porównanie z obs Δm
iu_i, iu_j = np.triu_indices(21, k=1)

fig, axes = plt.subplots(2, 2, figsize=(10, 9))
for ax, k in zip(axes.ravel(), sample_idx):
    pred_k = scale * S_predict[k]
    obs_k = delta_obs[k][iu_i, iu_j]
    corr = np.corrcoef(pred_k, obs_k)[0, 1]
    ax.scatter(obs_k, pred_k, s=12, alpha=0.6)
    lo, hi = min(obs_k.min(), pred_k.min()), max(obs_k.max(), pred_k.max())
    ax.plot([lo, hi], [lo, hi], 'r--', alpha=0.5)
    ax.set_xlabel("Δm obserwowane [ms]"); ax.set_ylabel("S·I predykcja [ms]")
    ax.set_title(f"Próbka Data1 #{k}, corr={corr:.3f}")
fig.suptitle(f"Walidacja forward modelu (skalibrowana geometria, scale={scale:.3f})", y=1.001)
plt.tight_layout()
plt.show()"""))

CELLS.append(code(r"""# §4.10 Mapy wrażliwości dla wybranych par czujników.
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
pairs = [(0, 5), (0, 10), (5, 15), (3, 17)]
pair_list = geometry.sensor_pairs(symmetric=True)
for ax, (i, j) in zip(axes, pairs):
    row_idx = pair_list.index((i, j))
    sens_map = S[row_idx].reshape(64, 64)
    ax.imshow(sens_map, cmap='hot')
    pos = geometry.sensor_positions
    ax.scatter([pos[i, 1], pos[j, 1]], [pos[i, 0], pos[j, 0]], c='lime', s=80, edgecolors='black', linewidths=2)
    ax.set_title(f"Para ({i},{j})")
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Przykładowe mapy wrażliwości S (wiersze macierzy S)", y=1.02)
plt.tight_layout()
plt.show()"""))

# ====================================================================== §5
CELLS.append(md(r"""## §5. Podział danych, metryki i baseline kontrolny"""))

CELLS.append(code(r"""# §5.1 Stratyfikowany split (zachowuje proporcje klas).
train_idx, val_idx, test_idx = stratified_split(
    dataset.n_phantoms, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
    random_state=RANDOM_STATE,
)
print(f"train: {len(train_idx)},  val: {len(val_idx)},  test: {len(test_idx)}")"""))

CELLS.append(code(r"""# §5.2 Tabela proporcji klas w trzech splitach.
rows = []
for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
    d = class_distribution(idx, dataset.n_phantoms)
    rows.append({"split": name, "total": len(idx), **{f"klasa_{k}": v for k, v in d.items()}})
df_split = pd.DataFrame(rows)
df_split"""))

CELLS.append(md(r"""### 5.3 Metryki ewaluacji

Pięć metryk, dwie grupy:

**Segmentacja binarna** (po progu `> 0.5` lub adaptywnym):
- **IoU** = |A ∩ B| / |A ∪ B| — najsurowsza, wymaga pokrycia obszaru
- **Dice** = 2|A ∩ B| / (|A| + |B|) — zawsze ≥ IoU, mniej rygorystyczna
- **phantom_position_error** — odległość centroidów wykrytych obiektów od GT
  (Hungarian matching, w pikselach)

**Jakość obrazu ciągłego** [0,1]:
- **SSIM** — strukturalna podobność (skimage)
- **MSE** — błąd kwadratowy per piksel

API: `compute_all_metrics(y_true, y_pred_raw, y_pred_segmented)` w `ust_toolbox.evaluation.metrics`."""))

CELLS.append(code(r"""# §5.4 DummyReconstructor jako dolna granica.
import sys
sys.path.insert(0, str(Path("..").resolve()))
from tests.conftest import DummyReconstructor

dummy = DummyReconstructor(seed=0, density=0.05)
dummy_results = run_benchmark(
    {"Dummy": dummy},
    M_clean[test_idx], dataset.masks[test_idx], dataset.n_phantoms[test_idx],
    per_class=True, verbose=False,
)
dummy_all = dummy_results[dummy_results.n_phantoms_class == "all"].iloc[0]
print(f"Dummy (rzadka losowa maska, density=0.05): IoU={dummy_all['iou']:.4f}, "
      f"Dice={dummy_all['dice']:.4f}, phantom_err={dummy_all['phantom_error']:.2f} px")"""))

CELLS.append(md(r"""### 5.5 Dummy baseline — sanity check

`Dummy` zwraca rzadką losową maskę (5% pikseli aktywnych) niezależnie od pomiaru.
Wszystkie poniższe metody **muszą pobić** te liczby, inaczej nie odróżniają się
od czystego szumu.

Dummy IoU ≈ **0.013** — odpowiada teoretycznej wartości `density² ≈ 0.0025`
(z poprawką na batch averaging)."""))

# ====================================================================== §6
CELLS.append(md(r"""## §6. CURI (Combined Upsampled Ray Integration)

Z Wykładu 2: CURI = **R**ay **I**ntegration + **C**ząstki (LoG) + **U**psampling.

Pipeline:
1. **RI** (backprojection): $I_{raw} = \text{sign} \cdot S^T \cdot \Delta m$
   z normalizacją per piksel (kompensacja nierównomiernego pokrycia promieniami)
2. **C** (Mexican-hat): $I_{log} = -\nabla^2_\sigma I_{raw}$ — wzmacnia lokalne maksima
3. **U** (smoothing): $I_{final} = G_\sigma * I_{log}$, normalizacja [0,1]"""))

CELLS.append(code(r"""# §6.2 Rdzeń CURI — pokazane wprost na jednej próbce.
demo_idx = np.where(dataset.n_phantoms == 2)[0][5]
M_demo = M_clean[demo_idx]
mask_demo = dataset.masks[demo_idx]

# Krok 1: backprojection (RI)
delta_m = flatten_measurement(M_demo - m_null, symmetric=True)  # (210,)
SIGN = +1  # po tuningu Fazy 3.5 (chociaż Δm < 0; patrz §6.7)
I_raw = SIGN * (S.T @ delta_m)  # (4096,)

# Krok 2: normalizacja per piksel
col_sums = np.where(S.sum(axis=0) > 1e-9, S.sum(axis=0), 1.0)
I_raw = I_raw / col_sums
I_raw = I_raw.reshape(64, 64)

# Krok 3: LoG
I_log = -gaussian_laplace(I_raw, sigma=3.0)

# Krok 4: smoothing
I_smooth = gaussian_filter(I_log, sigma=2.0)

# Krok 5: normalizacja [0,1]
lo, hi = I_smooth.min(), I_smooth.max()
I_final = (I_smooth - lo) / (hi - lo + 1e-12)

fig, axes = plt.subplots(1, 5, figsize=(18, 4))
panels = [(mask_demo, "GT mask"), (I_raw, "1. RI (backprojection)"),
          (I_log, "2. -LoG (Mexican-hat)"), (I_smooth, "3. + smoothing"),
          (I_final, "4. + normalizacja [0,1]")]
for ax, (img, title) in zip(axes, panels):
    im = ax.imshow(img, cmap='hot' if title != 'GT mask' else 'gray')
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.045)
fig.suptitle(f"Pipeline CURI krok-po-kroku (próbka idx={demo_idx}, klasa 2 fantomy)", y=1.02)
plt.tight_layout()
plt.show()"""))

CELLS.append(code(r"""# §6.3 Pełne wywołanie CURI z cache'em hiperparametrów.
PHASE4_SUMMARY = EXPERIMENTS_DIR / "phase4_summary.json"

def load_curi(cache_path: Path) -> CURIReconstructor:
    h = json.loads(cache_path.read_text(encoding="utf-8"))["curi_hyperparams"]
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

if PHASE4_SUMMARY.exists() and not FORCE_RECOMPUTE:
    curi = load_curi(PHASE4_SUMMARY)
    print("CURI wczytane z cache'a:", PHASE4_SUMMARY.name)
else:
    curi = CURIReconstructor(S=S, m_null=m_null, use_postprocessing=True)
    curi.fit(M_clean[train_idx], dataset.masks[train_idx],
             M_clean[val_idx], dataset.masks[val_idx])
print("CURI hyperparams:", curi.get_hyperparameters())"""))

CELLS.append(code(r"""# §6.4 Galeria rekonstrukcji CURI — 4 próbki z każdej klasy.
rng = np.random.default_rng(1)
picks = []
for cls in range(4):
    idx = np.where(dataset.n_phantoms == cls)[0]
    picks.extend(rng.choice(idx, size=4, replace=False))
picks = np.array(picks)
preds_curi = curi.predict_batch(M_clean[picks], mode="raw")

fig, axes = plt.subplots(4, 8, figsize=(20, 10))
for cls in range(4):
    for j in range(4):
        idx = picks[cls * 4 + j]
        axes[cls, 2 * j].imshow(dataset.masks[idx], cmap='gray', vmin=0, vmax=1)
        axes[cls, 2 * j].set_title(f"GT klasa={cls}", fontsize=9)
        axes[cls, 2 * j + 1].imshow(preds_curi[cls * 4 + j], cmap='hot', vmin=0, vmax=1)
        axes[cls, 2 * j + 1].set_title("CURI raw", fontsize=9)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("CURI: GT vs rekonstrukcja, 4 próbki × 4 klasy", y=1.001)
plt.tight_layout()
plt.show()"""))

CELLS.append(code(r"""# §6.5 Metryki CURI na walidacji per klasa.
results_curi_val = run_benchmark(
    {"CURI": curi},
    M_clean[val_idx], dataset.masks[val_idx], dataset.n_phantoms[val_idx],
    per_class=True, verbose=False,
)
results_curi_val[["method", "n_phantoms_class", "iou", "dice", "ssim", "mse", "phantom_error", "n_samples"]]"""))

CELLS.append(md(r"""### 6.6 Interpretacja wyników CURI

- **IoU all ~0.24, klasa 1 ~0.18** — istotnie powyżej Dummy (0.013), ale daleko od ideału
- **phantom_error ~2.3 px** dla klasy 1 — **bardzo dobra lokalizacja** (fantom
  ma promień ~4 px). Środek chmury rekonstrukcji niemal dokładnie na fantomie.
- **IoU rośnie z liczbą fantomów** (0.18 → 0.25 → 0.30) — zaskakujące intuicyjnie,
  ale wyjaśnione fizycznie: chmury rekonstrukcji są ZA SZEROKIE dla pojedynczych
  fantomów. Przy wielu fantomach chmury się „nakładają" na większy obszar GT
  → IoU rośnie automatycznie."""))

CELLS.append(code(r"""# §6.7 Zaskoczenie — sign=+1 mimo że Δm < 0.
delta_m_class1 = (M_clean[dataset.n_phantoms == 1] - m_null)
iu = np.triu_indices(21, k=1)
delta_values = delta_m_class1[:, iu[0], iu[1]]
print(f"Średnie Δm dla klasy 1 fantom: {delta_values.mean():+.2f} ms")
print(f"Mediana Δm: {np.median(delta_values):+.2f} ms")
print(f"% par z Δm < 0: {100*(delta_values < 0).mean():.1f}%")
print("\nNaiwna intuicja: fantom spowalnia falę → Δm > 0 → sign=-1 dla I = -S.T·Δm > 0")
print(f"Rzeczywistość: Δm < 0 (fantom PRZYSPIESZA falę)")
print(f"Empiryczny tuning wybrał: sign={curi.sign} (po normalizacji per piksel)")"""))

CELLS.append(md(r"""### 6.8 Wniosek metodyczny

Tuning empiryczny przebił intuicję fizyczną. Powód: po **normalizacji
per piksel** (`/col_sums`) i kombinacji z `-gaussian_laplace`, znaki kompensują
się tak że `sign=+1` daje pozytywne piki w miejscach fantomów. Lekcja: w
podobnych pipeline'ach **zawsze tunować znak transformacji** zamiast wnosić go
z fizyki — łatwo o subtelny błąd znakowy."""))

# ====================================================================== §7
CELLS.append(md(r"""## §7. Tikhonow bezpośredni — *negative result*

Z Wykładu 2: minimalizacja $||S \cdot I - \Delta m||^2 + \lambda ||I||^2$ daje
rozwiązanie closed-form:

$$I = (S^T S + \lambda \cdot I_{mat})^{-1} S^T \Delta m$$

Wybór $\lambda$ przez **współczynnik uwarunkowania**:

$$C(\lambda) = \frac{\sigma_{max}^2 + \lambda}{\sigma_{min}^2 + \lambda}$$

Wymagana $\lambda^*$ taka że $C(\lambda^*) = \text{target\_cond}$ (domyślnie 100).
Rozwiązanie analityczne: $\lambda^* = (\sigma_{max}^2 - \text{tc} \cdot \sigma_{min}^2)/(\text{tc} - 1)$."""))

CELLS.append(code(r"""# §7.2 Krzywa C(λ) wprost.
U_S, sigma_S, Vt_S = np.linalg.svd(S, full_matrices=False)
sigma_max, sigma_min = sigma_S[0], sigma_S[-1]
print(f"σ_max = {sigma_max:.4f},  σ_min = {sigma_min:.4f},  cond(S) = {sigma_max/sigma_min:.2f}")

lambdas = np.geomspace(1e-6 * sigma_max**2, 1e2 * sigma_max**2, 200)
cond_curve = (sigma_max**2 + lambdas) / (sigma_min**2 + lambdas)
target_cond = 100.0
lambda_chosen = (sigma_max**2 - target_cond * sigma_min**2) / (target_cond - 1)
print(f"λ dla target_cond={target_cond}: {lambda_chosen:.4e}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.loglog(lambdas, cond_curve, label="C(λ)")
ax.axvline(lambda_chosen, color='red', ls='--', label=f"λ* = {lambda_chosen:.3g}")
ax.axhline(target_cond, color='gray', ls=':', label=f"target_cond = {target_cond}")
ax.set_xlabel("λ"); ax.set_ylabel("C(λ)"); ax.set_title("Tikhonow: krzywa uwarunkowania")
ax.legend()
plt.show()"""))

CELLS.append(code(r"""# §7.3 Tikhonow przez klasę (z cache'em).
def load_tikhonov(cache_path: Path) -> TikhonovReconstructor:
    h = json.loads(cache_path.read_text(encoding="utf-8"))["tikhonov_hyperparams"]
    return TikhonovReconstructor(
        S=S, m_null=m_null,
        lambda_=h["lambda_"], target_cond=h["target_cond"],
        sign=h["sign"], smooth_sigma=h["smooth_sigma"],
    )

if PHASE4_SUMMARY.exists() and not FORCE_RECOMPUTE:
    tikhonov = load_tikhonov(PHASE4_SUMMARY)
    print("Tikhonow wczytany z cache'a:", PHASE4_SUMMARY.name)
else:
    tikhonov = TikhonovReconstructor(S=S, m_null=m_null, target_cond=100.0)
    tikhonov.fit(M_clean[train_idx], dataset.masks[train_idx],
                 M_clean[val_idx], dataset.masks[val_idx])
print(f"Tikhonow λ = {tikhonov.lambda_:.4e}")"""))

CELLS.append(code(r"""# §7.4 Wizualizacja: Tikhonow daje szum wysokoczęstotliwościowy.
preds_tikh = tikhonov.predict_batch(M_clean[picks[8:12]], mode="raw")  # klasa 2
fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for j, idx in enumerate(picks[8:12]):
    axes[0, j].imshow(dataset.masks[idx], cmap='gray', vmin=0, vmax=1)
    axes[0, j].set_title(f"GT (klasa 2)", fontsize=10)
    axes[1, j].imshow(preds_tikh[j], cmap='hot', vmin=0, vmax=1)
    axes[1, j].set_title("Tikhonow raw", fontsize=10)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Tikhonow bezpośredni — szum wysokoczęstotliwościowy bez czytelnej struktury", y=1.001)
plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""### 7.5 Kluczowy wniosek — motywacja BWTR

> Tikhonow bezpośredni w przestrzeni pikselowej (210 równań, **4096
> niewiadomych = 20× niedookreślenie**) z natury nie może działać. Wzór wyboru
> λ z Wykładu 2 zakłada problem **nadokreślony** ($n_{eq} > n_{unk}$), którego
> u nas nie mamy. Dlatego $\lambda^*$ wychodzi bardzo małe (~5e-3), pseudoinwers
> zachowuje się prawie jak nieregularyzowany — daje szum.

> Ten negative result motywuje **BWTR** — kompresja DCT-blokowa redukuje liczbę
> niewiadomych z 4096 do 192, problem staje się **nadokreślony** (210 > 192),
> Tikhonow w przestrzeni współczynników działa zgodnie z teorią."""))

# ====================================================================== §8
CELLS.append(md(r"""## §8. BWTR (Block-Wise Transform + Regularization)

Metoda główna z Wykładu 3. Idea: parametryzujemy obraz przez **niewiele
współczynników DCT blokowy** zamiast 4096 pikseli.

Pipeline:
1. Buduj $J_{DCT} = S \cdot D^T$ (210 × 192) — operator pomiarowy w przestrzeni DCT
2. Rozwiąż $b = (J^T J + \lambda I)^{-1} J^T \Delta m$ — Tichonow w przestrzeni współczynników
3. Dekompresja $I_{flat} = D^T \cdot b$, reshape do (64, 64)
4. Postprocessing: smoothing + segmentacja"""))

CELLS.append(code(r"""# §8.2 DCT blokowy — demo na jednej masce.
demo_mask = dataset.masks[dataset.n_phantoms == 2][5]
coeffs, meta = dct_block_compress(demo_mask, block_size=8, n_coefficients=3)
demo_reconstructed = dct_block_decompress(coeffs, meta)

# Mapa współczynników DCT do wizualizacji (n_blocks_y × n_blocks_x × 3 → mozaika).
coef_map = coeffs.reshape(8, 8, 3)
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(demo_mask, cmap='gray', vmin=0, vmax=1)
axes[0].set_title(f"Oryginalna maska (klasa 2)\n{int(demo_mask.sum())} aktywnych pikseli")
for k, lbl in enumerate(["DCT[0,0] (DC)", "DCT[0,1]", "DCT[1,0]"]):
    axes[k + 1].imshow(coef_map[:, :, k], cmap='RdBu_r')
    axes[k + 1].set_title(f"Współczynnik {lbl}\n(8×8 bloków)")
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.show()

mse_lossy = float(((demo_mask - demo_reconstructed) ** 2).mean())
print(f"MSE rekonstrukcji po kompresji 4096 → 192 wartości: {mse_lossy:.4f}")"""))

CELLS.append(md(r"""### 8.3 Interpretacja kompresji

Maska 64×64 = **4096 wartości** → 64 bloki × 3 współczynniki DCT = **192 wartości**.
Współczynnik redukcji wymiaru: **21×**.

Mapy współczynników (panele 2-4) pokazują:
- **DCT[0,0]** (DC): średnia jasność w każdym bloku — niemal binarne, lokalizuje obecność fantomu
- **DCT[0,1]**, **DCT[1,0]**: niskie częstotliwości w blokach — wychwytują krawędzie

To **kluczowa intuicja**: 3 współczynniki na blok wystarczają, by zakodować
przybliżoną pozycję i kształt fantomów. Reszta to detale wysokoczęstotliwościowe
(szum)."""))

CELLS.append(code(r"""# §8.4 Macierze D, D_inv, J_DCT — sanity check.
D = build_compression_matrix(image_shape=(64, 64), block_size=8, n_coefficients=3)
D_inv = build_decompression_matrix(image_shape=(64, 64), block_size=8, n_coefficients=3)
J_DCT = S @ D_inv

print(f"D.shape         = {D.shape}     (192 × 4096)")
print(f"D_inv.shape     = {D_inv.shape} (4096 × 192)")
print(f"D @ D.T == I    = {np.allclose(D @ D.T, np.eye(192), atol=1e-10)}")  # ortonormalność wierszy
print(f"D_inv ≈ D.T     = {np.allclose(D_inv, D.T, atol=1e-10)}")
print(f"J_DCT.shape     = {J_DCT.shape} ← nadokreślony (210 > 192)")
print(f"cond(J_DCT)     = {np.linalg.cond(J_DCT):.2f}")"""))

CELLS.append(code(r"""# §8.5 Pełen pipeline BWTR — pokazany wprost na jednej próbce.
M_demo_bwtr = M_clean[demo_idx]
delta_m_demo = flatten_measurement(M_demo_bwtr - m_null, symmetric=True)  # (210,)

# Krok 1: pseudoinwers regularyzowany w przestrzeni DCT (SVD).
lambda_bwtr = 24.96  # z phase4_summary.json
U_J, sigma_J, Vt_J = np.linalg.svd(J_DCT, full_matrices=False)
d_filter = sigma_J / (sigma_J**2 + lambda_bwtr)
K_bwtr = Vt_J.T @ np.diag(d_filter) @ U_J.T  # (192, 210)

# Krok 2: rozwiąż w przestrzeni DCT
SIGN_BWTR = +1  # tuning Fazy 4
b_coefs = SIGN_BWTR * (K_bwtr @ delta_m_demo)  # (192,)

# Krok 3: dekompresja
I_flat = D_inv @ b_coefs  # (4096,)
I_bwtr_raw = I_flat.reshape(64, 64)

# Krok 4: smoothing + normalizacja
I_bwtr_smooth = gaussian_filter(I_bwtr_raw, sigma=1.0)
lo, hi = I_bwtr_smooth.min(), I_bwtr_smooth.max()
I_bwtr_final = (I_bwtr_smooth - lo) / (hi - lo + 1e-12)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(dataset.masks[demo_idx], cmap='gray', vmin=0, vmax=1)
axes[0].set_title("GT (klasa 2)")
axes[1].imshow((M_demo_bwtr - m_null), cmap='RdBu_r')
axes[1].set_title("Δm (21×21)")
axes[2].imshow(I_bwtr_raw, cmap='hot')
axes[2].set_title("BWTR raw\n(po D⁻¹ · b)")
axes[3].imshow(I_bwtr_final, cmap='hot', vmin=0, vmax=1)
axes[3].set_title("+ smooth + [0,1]")
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.show()
print(f"λ_BWTR = {lambda_bwtr}, sign = +{SIGN_BWTR}, cond(J^T J + λI) = "
      f"{(sigma_J[0]**2 + lambda_bwtr)/(sigma_J[-1]**2 + lambda_bwtr):.1f}")"""))

CELLS.append(code(r"""# §8.6 BWTR przez klasę z cache'em.
def load_bwtr(cache_path: Path) -> BWTRReconstructor:
    h = json.loads(cache_path.read_text(encoding="utf-8"))["bwtr_hyperparams"]
    return BWTRReconstructor(
        S=S, m_null=m_null,
        block_size=h["block_size"], n_coefficients=h["n_coefficients"],
        lambda_=h["lambda_"], target_cond=h["target_cond"],
        sign=h["sign"], smooth_sigma=h["smooth_sigma"],
        symmetric=h["symmetric"],
        use_postprocessing=h["use_postprocessing"],
        simple_threshold=h["simple_threshold"],
    )

if PHASE4_SUMMARY.exists() and not FORCE_RECOMPUTE:
    bwtr = load_bwtr(PHASE4_SUMMARY)
    print("BWTR wczytany z cache'a:", PHASE4_SUMMARY.name)
else:
    bwtr = BWTRReconstructor(S=S, m_null=m_null, block_size=8, n_coefficients=3)
    bwtr.fit(M_clean[train_idx], dataset.masks[train_idx],
             M_clean[val_idx], dataset.masks[val_idx])
print("BWTR hyperparams:")
for k, v in bwtr.get_hyperparameters().items():
    print(f"  {k}: {v}")"""))

CELLS.append(code(r"""# §8.7 Galeria rekonstrukcji BWTR — 4 próbki × 4 klasy.
preds_bwtr = bwtr.predict_batch(M_clean[picks], mode="raw")
fig, axes = plt.subplots(4, 8, figsize=(20, 10))
for cls in range(4):
    for j in range(4):
        idx = picks[cls * 4 + j]
        axes[cls, 2 * j].imshow(dataset.masks[idx], cmap='gray', vmin=0, vmax=1)
        axes[cls, 2 * j].set_title(f"GT klasa={cls}", fontsize=9)
        axes[cls, 2 * j + 1].imshow(preds_bwtr[cls * 4 + j], cmap='hot', vmin=0, vmax=1)
        axes[cls, 2 * j + 1].set_title("BWTR raw", fontsize=9)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("BWTR: GT vs rekonstrukcja, 4 próbki × 4 klasy", y=1.001)
plt.tight_layout()
plt.show()"""))

CELLS.append(code(r"""# §8.8 Metryki BWTR na walidacji.
results_bwtr_val = run_benchmark(
    {"BWTR": bwtr},
    M_clean[val_idx], dataset.masks[val_idx], dataset.n_phantoms[val_idx],
    per_class=True, verbose=False,
)
results_bwtr_val[["method", "n_phantoms_class", "iou", "dice", "ssim", "mse", "phantom_error", "n_samples"]]"""))

CELLS.append(md(r"""### 8.9 Obserwacja jakościowa

BWTR daje **bardziej zwarte** rekonstrukcje niż CURI — chmury są mniejsze i
bardziej skupione wokół rzeczywistych pozycji fantomów. To bezpośredni efekt
**blokowości DCT**: każdy blok 8×8 jest rekonstruowany niezależnie, więc sygnał
nie „rozlewa się" w głąb sąsiednich bloków.

Konsekwencje:
- **MSE niższe** (lepsza jakość obrazu ciągłego)
- **IoU porównywalne** z CURI (próg 0.5 daje podobne pokrycie)
- **phantom_error wyższe** dla małych fantomów (BWTR rozmieszcza energię na
  granice bloków — utrudnia precyzyjną lokalizację centroidu)"""))

# ====================================================================== §9
CELLS.append(md(r"""## §9. Ablacje BWTR (TYLKO na walidacji)

Cztery ablacje — testują wpływ kluczowych decyzji projektowych. Wszystkie
**TYLKO na walidacji**, by nie naruszać czystości zbioru testowego.

W ablacjach **zafixowane** parametry pomocnicze (λ, threshold, sign) z bazowego
BWTR — zmienia się tylko wymiar ablacji."""))

# Ablacja A
CELLS.append(md(r"""### 9.A Liczba współczynników DCT

Pytanie: czy 3 z Wykładu 3 to optymalna liczba? Czy nadokreśloność (210 > n_unk) jest kluczowa?"""))

CELLS.append(code(r"""abl_a_csv = EXPERIMENTS_DIR / "ablations" / "ablation_n_coefficients.csv"
df_a = pd.read_csv(abl_a_csv)
df_a"""))

CELLS.append(code(r"""# Wykres ablacji A.
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].plot(df_a["n_coefficients"], df_a["iou"], "o-", color="tab:blue")
axes[0].set_xlabel("n_coefficients"); axes[0].set_ylabel("IoU"); axes[0].set_title("IoU vs n_coef")
axes[0].axvline(3, color='gray', ls='--', label='n=3 (Wykład 3)')
axes[0].axvline(6, color='red', ls=':', label='n=6 (sweet spot)')
axes[0].legend()
axes[1].plot(df_a["n_coefficients"], df_a["dice"], "o-", color="tab:orange")
axes[1].set_xlabel("n_coefficients"); axes[1].set_ylabel("Dice"); axes[1].set_title("Dice")
axes[2].plot(df_a["n_coefficients"], df_a["phantom_error"], "o-", color="tab:green")
axes[2].set_xlabel("n_coefficients"); axes[2].set_ylabel("phantom_err [px]"); axes[2].set_title("phantom_error")
for ax in axes:
    ax.grid(True, alpha=0.3)
fig.suptitle("Ablacja A: liczba współczynników DCT")
plt.tight_layout()
plt.show()
print("Sweet spot: n_coef=6 (IoU=0.274). n=3 z Wykładu 3 daje 0.268, blisko.")"""))

# Ablacja B
CELLS.append(md(r"""### 9.B Rozmiar bloku DCT

Pytanie: czy 8×8 z Wykładu 3 jest optymalne dla siatki 64×64?
n_coefficients dobierane tak, by zachować stosunek ~3/64 (porównywalna kompresja)."""))

CELLS.append(code(r"""abl_b_csv = EXPERIMENTS_DIR / "ablations" / "ablation_block_size.csv"
df_b = pd.read_csv(abl_b_csv)
df_b"""))

CELLS.append(code(r"""fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].bar(df_b["block_size"].astype(str), df_b["iou"], color=['tab:green', 'tab:blue', 'tab:orange'])
axes[0].set_xlabel("block_size"); axes[0].set_ylabel("IoU"); axes[0].set_title("IoU vs block_size")
for i, v in enumerate(df_b["iou"]):
    axes[0].text(i, v + 0.005, f"{v:.3f}", ha='center')
axes[1].bar(df_b["block_size"].astype(str), df_b["dice"], color=['tab:green', 'tab:blue', 'tab:orange'])
axes[1].set_xlabel("block_size"); axes[1].set_ylabel("Dice")
axes[2].bar(df_b["block_size"].astype(str), df_b["phantom_error"], color=['tab:green', 'tab:blue', 'tab:orange'])
axes[2].set_xlabel("block_size"); axes[2].set_ylabel("phantom_err [px]")
fig.suptitle("Ablacja B: rozmiar bloku")
plt.tight_layout()
plt.show()
print("block_size=4 daje najlepszy IoU (0.283 vs 0.268 dla 8x8). Drobniejsza siatka = lepsza lokalność.")"""))

# Ablacja C
CELLS.append(md(r"""### 9.C Wygładzanie końcowe (smooth_sigma)"""))

CELLS.append(code(r"""abl_c_csv = EXPERIMENTS_DIR / "ablations" / "ablation_smooth.csv"
df_c = pd.read_csv(abl_c_csv)
df_c"""))

CELLS.append(code(r"""fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].plot(df_c["smooth_sigma"], df_c["iou"], "o-", color="tab:blue")
axes[0].set_xlabel("smooth_sigma"); axes[0].set_ylabel("IoU"); axes[0].set_title("IoU")
axes[1].plot(df_c["smooth_sigma"], df_c["dice"], "o-", color="tab:orange")
axes[1].set_xlabel("smooth_sigma"); axes[1].set_ylabel("Dice"); axes[1].set_title("Dice")
axes[2].plot(df_c["smooth_sigma"], df_c["phantom_error"], "o-", color="tab:green")
axes[2].set_xlabel("smooth_sigma"); axes[2].set_ylabel("phantom_err [px]"); axes[2].set_title("phantom_err")
for ax in axes:
    ax.grid(True, alpha=0.3)
fig.suptitle("Ablacja C: wygładzanie końcowe (Gauss σ)")
plt.tight_layout()
plt.show()
print("Wygładzanie pomaga monotonicznie do σ=1.5 (IoU 0.251 → 0.274). Potem plateau.")"""))

# Ablacja D
CELLS.append(md(r"""### 9.D Symetryzacja: 210 vs 420 pomiarów

Pytanie: czy asymetria m_NULL (~2 ms, różnice elektroniki) niesie informację
fizyczną o fantomach?"""))

CELLS.append(code(r"""abl_d_csv = EXPERIMENTS_DIR / "ablations" / "ablation_symmetric.csv"
df_d = pd.read_csv(abl_d_csv)
df_d"""))

CELLS.append(code(r"""fig, axes = plt.subplots(1, 3, figsize=(14, 4))
labels = ["symmetric=True\n(210 par)", "symmetric=False\n(420 par)"]
axes[0].bar(labels, df_d["iou"], color=['tab:blue', 'tab:red'])
axes[0].set_ylabel("IoU"); axes[0].set_title("IoU")
for i, v in enumerate(df_d["iou"]):
    axes[0].text(i, v + 0.005, f"{v:.3f}", ha='center')
axes[1].bar(labels, df_d["dice"], color=['tab:blue', 'tab:red'])
axes[1].set_ylabel("Dice"); axes[1].set_title("Dice")
axes[2].bar(labels, df_d["phantom_error"], color=['tab:blue', 'tab:red'])
axes[2].set_ylabel("phantom_err [px]"); axes[2].set_title("phantom_err")
fig.suptitle("Ablacja D: 210 vs 420 pomiarów")
plt.tight_layout()
plt.show()
print("Symmetric=True (210) > False (420) — asymetria 2 ms to szum elektroniki, nie informacja fizyczna.")"""))

CELLS.append(md(r"""### 9.E Podsumowanie ablacji

| Ablacja | Wybór z Wykładu 3 | Optimum empiryczne | Wniosek |
|---|---|---|---|
| n_coefficients | 3 | **6** (IoU 0.274 vs 0.268) | Wykład 3 blisko optimum; n=6 daje minimalne +0.006 |
| block_size | 8×8 | **4×4** (IoU 0.283 vs 0.268) | Drobniejsza siatka lepiej lokalizuje fantomy 4 px |
| smooth_sigma | (nie sprecyzowano) | **1.5** | Wygładzanie pomaga, plateau powyżej 1.5 |
| symmetric | T (210) | **T** (0.268 vs 0.246) | Asymetria 2 ms to szum elektroniczny |

**Trzy z czterech** ablacji potwierdzają sensowność konfiguracji bazowej.
Dwie sugerują że konfiguracja Wykładu 3 jest **sensownym defaultem, ale nie
optymalna** dla naszej rozdzielczości 64×64."""))

# ====================================================================== §10
CELLS.append(md(r"""## §10. Główne porównanie na zbiorze testowym

Do tej pory korzystaliśmy wyłącznie z walidacji do strojenia. **Pierwsze
spojrzenie na test split** — zachowując czystość ewaluacji. Porównujemy
**pięć metod**: Dummy (dolna granica), trzy klasyczne (CURI, Tikhonow, BWTR)
oraz **MLP** — metodę sieciową, której pełny opis (architektura, ablacje,
weryfikacja uczciwości) znajduje się w §13. MLP był strojony wyłącznie na
walidacji i dotyka testu dokładnie raz — w tym benchmarku, razem z resztą."""))

CELLS.append(code(r"""# §10.2 Pełny benchmark 5 metod na test split (z cache).
benchmark_csv = NEURAL_DIR / "benchmark_test_5methods.csv"
mlp = MLPReconstructor.load(NEURAL_DIR / "mlp_final.pt")  # finalny model z §13
if benchmark_csv.exists() and not FORCE_RECOMPUTE:
    df_results = pd.read_csv(benchmark_csv)
    print("Wyniki z cache'a:", benchmark_csv.name)
else:
    df_results = run_benchmark(
        {"Dummy": dummy, "CURI": curi, "Tikhonow": tikhonov, "BWTR": bwtr,
         "MLP": mlp},
        M_clean[test_idx], dataset.masks[test_idx], dataset.n_phantoms[test_idx],
        per_class=True, verbose=True,
    )

df_results[["method", "n_phantoms_class", "iou", "dice", "ssim", "mse",
            "phantom_error", "n_samples"]].round(4)"""))

CELLS.append(code(r"""# §10.3 Tabela agregowana — wiersze 'all' per metoda.
df_all = df_results[df_results.n_phantoms_class == "all"][
    ["method", "iou", "dice", "ssim", "mse", "phantom_error", "n_samples"]
].copy().round(4)
df_all"""))

CELLS.append(md(r"""### 10.3a Asymetria pustych próbek — czemu agregat „all" jest mylący

Na 54 pustych próbkach testowych (klasa 0) MLP poprawnie przewiduje pustkę
(IoU=1.0 z konwencji pustego union), a metody klasyczne zawsze coś rysują
(IoU=0.0). Średnia „all" premiuje więc MLP za przypadki trywialne, a karze
klasyczne. **Uczciwszym agregatem jest średnia po próbkach z wtrąceniami**
(n=587) — raportujemy oba. Dodatkowo ICC (korelacja Pearsona pikseli) i RIE
(względny błąd L2) pozwalają zestawić wyniki z literaturą."""))

CELLS.append(code(r"""# §10.3b Agregat na próbkach z wtrąceniami + ICC/RIE (z cache Fazy B).
df_extra = pd.read_csv(NEURAL_DIR / "benchmark_test_extra_metrics.csv")
df_extra.columns = ["metoda", "IoU (z wtrąceniami)", "ICC (all)", "RIE (z wtrąceniami)"]
df_extra.round(4)"""))

CELLS.append(code(r"""# §10.4 Kluczowy wykres: IoU per klasa × metoda (5 metod).
methods5 = ["Dummy", "Tikhonow", "CURI", "BWTR", "MLP"]
colors5 = {"Dummy": "tab:gray", "Tikhonow": "tab:red", "CURI": "tab:orange",
           "BWTR": "tab:blue", "MLP": "tab:green"}

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), width_ratios=[1, 1.5])
ax = axes[0]
vals_poz = df_extra.set_index("metoda")["IoU (z wtrąceniami)"].loc[methods5]
bars = ax.barh(methods5, vals_poz, color=[colors5[m] for m in methods5], alpha=0.9)
for b, v in zip(bars, vals_poz):
    ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
ax.set_xlim(0, 1.09)
ax.set_xlabel("IoU (próbki z wtrąceniami)")
ax.set_title("(a) Agregat — próbki z wtrąceniami (n=587)")

ax = axes[1]
classes_all = ["0", "1", "2", "3"]
n_per_class = [54, 11, 426, 150]
width_bar = 0.16
x = np.arange(len(classes_all))
for i, m in enumerate(methods5):
    vals = [float(df_results[(df_results.method == m)
                             & (df_results.n_phantoms_class.astype(str) == c)]["iou"].iloc[0])
            for c in classes_all]
    ax.bar(x + (i - 2) * width_bar, vals, width_bar, label=m, color=colors5[m], alpha=0.9)
ax.set_xticks(x)
ax.set_xticklabels([f"klasa {c}\n(n={n})" for c, n in zip(classes_all, n_per_class)])
ax.set_ylabel("IoU")
ax.set_title("(b) Per klasa (na klasie 0 metody klasyczne mają IoU=0)")
ax.legend(fontsize=8.5, ncol=2)
fig.suptitle("Porównanie metod rekonstrukcji — IoU na zbiorze testowym (641 próbek)")
plt.tight_layout()
plt.show()"""))

CELLS.append(code(r"""# §10.5 BWTR vs CURI — delta IoU per klasa.
deltas = []
for klasa in ["all", "1", "2", "3"]:
    c_row = df_results[(df_results.method == "CURI") & (df_results.n_phantoms_class.astype(str) == klasa)]
    b_row = df_results[(df_results.method == "BWTR") & (df_results.n_phantoms_class.astype(str) == klasa)]
    if len(c_row) == 0 or len(b_row) == 0:
        continue
    ci, bi = float(c_row["iou"].iloc[0]), float(b_row["iou"].iloc[0])
    deltas.append({"klasa": klasa, "CURI": ci, "BWTR": bi, "delta": bi - ci, "winner": "BWTR" if bi > ci else "CURI"})
pd.DataFrame(deltas).round(4)"""))

CELLS.append(code(r"""# §10.5a Wilcoxon MLP vs BWTR / CURI (sparowany, IoU per próbka, z cache Fazy B).
_bench = json.loads((NEURAL_DIR / "benchmark_test_5methods.json").read_text(encoding="utf-8"))
pd.DataFrame([
    {"para": k.replace("_", " "), "n par": v["n_pairs"],
     "mediana Δ(IoU)": round(v["median_diff"], 3),
     "MLP lepszy / gorszy": f'{v["mlp_better_count"]} / {v["opponent_better_count"]}',
     "p-value": f'{v["p_value"]:.2e}'}
    for k, v in _bench["wilcoxon"].items()
])"""))

CELLS.append(md(r"""Przewaga MLP nad najlepszą metodą klasyczną jest istotna na poziomie
p≈10⁻⁹⁷ — przy 587 sparowanych próbkach MLP wygrywa na 586 (jedyny wyjątek to
opisany w §13.5 całkowity miss w klasie 1). Mediana różnicy IoU wynosi 0.72 —
to nie jest różnica strojenia, tylko klasy podejścia (dyskusja: §13.7)."""))

CELLS.append(code(r"""# §10.6 Galeria porównawcza (6 kolumn: GT | CURI seg | Tikhonow raw | BWTR raw | BWTR seg | MLP seg).
rng = np.random.default_rng(0)
picks_test = (
    list(rng.choice(test_idx[dataset.n_phantoms[test_idx] == 1], 2, replace=False))
    + list(rng.choice(test_idx[dataset.n_phantoms[test_idx] == 2], 3, replace=False))
    + list(rng.choice(test_idx[dataset.n_phantoms[test_idx] == 3], 3, replace=False))
)
M_pick = M_clean[picks_test]
masks_pick = dataset.masks[picks_test]
curi_seg = curi.predict_batch(M_pick, mode="segmented")
tikh_raw = tikhonov.predict_batch(M_pick, mode="raw")
bwtr_raw = bwtr.predict_batch(M_pick, mode="raw")
bwtr_seg = bwtr.predict_batch(M_pick, mode="segmented")
mlp_seg = mlp.predict_batch(M_pick, mode="segmented")

fig, axes = plt.subplots(8, 6, figsize=(16, 22))
titles = ["GT", "CURI seg", "Tikhonow raw", "BWTR raw", "BWTR seg", "MLP seg"]
for c, t in enumerate(titles):
    axes[0, c].set_title(t, fontsize=12)
for r, idx in enumerate(picks_test):
    cls = int(dataset.n_phantoms[idx])
    axes[r, 0].imshow(masks_pick[r], cmap='gray', vmin=0, vmax=1)
    axes[r, 0].set_ylabel(f"klasa={cls}", fontsize=10)
    iou_c = iou(masks_pick[r], curi_seg[r])
    axes[r, 1].imshow(curi_seg[r], cmap='gray', vmin=0, vmax=1)
    axes[r, 1].text(2, 60, f"IoU={iou_c:.3f}", color='lime', fontsize=10,
                    bbox=dict(facecolor='black', alpha=0.6))
    axes[r, 2].imshow(tikh_raw[r], cmap='hot', vmin=0, vmax=1)
    axes[r, 3].imshow(bwtr_raw[r], cmap='hot', vmin=0, vmax=1)
    iou_b = iou(masks_pick[r], bwtr_seg[r])
    axes[r, 4].imshow(bwtr_seg[r], cmap='gray', vmin=0, vmax=1)
    axes[r, 4].text(2, 60, f"IoU={iou_b:.3f}", color='lime', fontsize=10,
                    bbox=dict(facecolor='black', alpha=0.6))
    iou_m = iou(masks_pick[r], mlp_seg[r])
    axes[r, 5].imshow(mlp_seg[r], cmap='gray', vmin=0, vmax=1)
    axes[r, 5].text(2, 60, f"IoU={iou_m:.3f}", color='lime', fontsize=10,
                    bbox=dict(facecolor='black', alpha=0.6))
    for c in range(6):
        axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
fig.suptitle("Galeria porównawcza: CURI / Tikhonow / BWTR / MLP (test split)", y=1.001)
plt.tight_layout()
plt.show()"""))

CELLS.append(code(r"""# §10.7 Best/worst BWTR vs CURI — per-sample analysis.
sub = test_idx[dataset.n_phantoms[test_idx] >= 1]
masks_sub = dataset.masks[sub]
curi_seg_sub = curi.predict_batch(M_clean[sub], mode="segmented")
bwtr_seg_sub = bwtr.predict_batch(M_clean[sub], mode="segmented")
bwtr_raw_sub = bwtr.predict_batch(M_clean[sub], mode="raw")
iou_curi_arr = np.array([iou(masks_sub[i], curi_seg_sub[i]) for i in range(len(sub))])
iou_bwtr_arr = np.array([iou(masks_sub[i], bwtr_seg_sub[i]) for i in range(len(sub))])
deltas_arr = iou_bwtr_arr - iou_curi_arr
top3 = np.argsort(deltas_arr)[-3:][::-1]
bot3 = np.argsort(deltas_arr)[:3]

fig, axes = plt.subplots(6, 3, figsize=(11, 18))
for r, (i, lab) in enumerate(zip(list(top3) + list(bot3), ["BEST"] * 3 + ["WORST"] * 3)):
    axes[r, 0].imshow(masks_sub[i], cmap='gray', vmin=0, vmax=1)
    axes[r, 0].set_title(f"{lab}: GT (klasa={int(dataset.n_phantoms[sub[i]])})", fontsize=10)
    axes[r, 1].imshow(curi_seg_sub[i], cmap='gray', vmin=0, vmax=1)
    axes[r, 1].set_title(f"CURI IoU={iou_curi_arr[i]:.3f}", fontsize=10)
    axes[r, 2].imshow(bwtr_raw_sub[i], cmap='hot', vmin=0, vmax=1)
    axes[r, 2].set_title(f"BWTR IoU={iou_bwtr_arr[i]:.3f}  Δ={deltas_arr[i]:+.3f}", fontsize=10)
    for c in range(3):
        axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
fig.suptitle("BWTR vs CURI: 3 best / 3 worst (test split)", y=1.001)
plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""### 10.8 Interpretacja głównych wyników

**Rankingi per metryka** (test, 641 próbek):

| Metryka | 1. miejsce | najlepsza klasyczna | 3. klasyczna | Dummy |
|---|---|---|---|---|
| IoU (z wtrąceniami) | **MLP 0.973** | BWTR 0.267 | CURI 0.262 | 0.015 |
| MSE (all, ↓) | **MLP 0.0007** | BWTR 0.145 | CURI 0.181 | 0.068 |
| ICC | **MLP 0.984** | BWTR 0.484 | CURI 0.406 | −0.001 |
| RIE (z wtrąceniami, ↓) | **MLP 0.118** | BWTR 2.47 | CURI 2.84 | 1.81 |
| phantom_err (↓) | **MLP 0.13 px** | BWTR 6.75 px | CURI 6.96 px | 21.6 px |

**Wnioski**:
- **MLP gra w innej lidze** — ale i w innej grze: wykorzystuje prior kształtu
  wyuczony z danych (wszystkie fantomy to dyski ~40 px), redukując problem do
  detekcji + lokalizacji. Metody klasyczne rekonstruują dowolny obraz 4096
  pikseli z 210 pomiarów, bez założeń o kształcie (pełna dyskusja: §13.5, §13.7)
- Wśród klasycznych: **BWTR i CURI mają różne profile błędu** — BWTR wygrywa
  w jakości obrazu (MSE −20%) i klasach 1–2, CURI w lokalizacji i klasie 3
- Tikhonow bezpośredni przegrywa wszędzie — zgodnie z teorią (problem
  niedookreślony); to negative result motywujący kompresję BWTR
- **Dummy 0.013–0.015 jest dolną granicą** — wszystkie realne metody ją biją"""))

# ====================================================================== §11
CELLS.append(md(r"""## §11. Podsumowanie

### 11.1 Kluczowe liczby projektu

| Wymiar | Wartość |
|---|---|
| Próbek w datasecie | 4272 (Data0: 361, Data1: 77, Data2: 2835, Data3: 999) |
| Outlierów obsłużonych | 868 (>300 ms, prawdopodobnie przepełnienie 2¹⁵) |
| Geometria | 21 czujników, okręg, kalibracja przez MDS na m_NULL |
| Macierz wrażliwości | S ∈ ℝ²¹⁰ˣ⁴⁰⁹⁶ (`chosen_S_config.json`) |
| Forward correlation | 0.53 (plateau, uzasadnione fizycznie) |
| Testów jednostkowych | **119 passed** |
| Najlepszy IoU (test, z wtrąceniami) | **MLP 0.973** (Wilcoxon vs BWTR p≈8·10⁻⁹⁸) |
| Najlepsza metoda klasyczna (IoU, all) | **BWTR 0.244** |
| Najlepszy IoU klasyczny (klasa 1) | **BWTR 0.189** |
| Najlepszy MSE klasyczny (test) | **BWTR 0.145** (-20% vs CURI) |
| Najlepsza lokalizacja klasyczna (klasa 1) | **CURI 2.33 px** |
| MLP — model | 4.83M parametrów, trening 234 s (raz), inferencja 0.10 ms/próbkę |"""))

CELLS.append(code(r"""# §11.2 Finalna tabela do raportu PDF.
final = df_results[df_results.n_phantoms_class == "all"][
    ["method", "iou", "dice", "ssim", "mse", "phantom_error", "time_per_sample_ms"]
].sort_values("iou", ascending=False).round(4)
final"""))

CELLS.append(md(r"""### 11.3 Wnioski merytoryczne

1. **Cel projektu zrealizowany.** BWTR (metoda główna z Wykładu 3) osiągnął
   wyniki **co najmniej porównywalne** z baseline'em CURI, a w niektórych
   metrykach (MSE, IoU klasa 1 i 2) **wyraźnie lepsze**.
2. **Tikhonow bezpośredni nie radzi sobie** z problemem niedookreślonym
   (210 vs 4096 niewiadomych). To uzasadnia istnienie BWTR — kompresja DCT
   zamienia problem na nadokreślony (210 vs 192).
3. **Ablacje** (BWTR: §9, MLP: §13.3) udokumentowały decyzje konfiguracyjne.
   Dwie ablacje BWTR (n_coefficients=6, block_size=4) sugerują, że konfiguracja
   Wykładu 3 nie jest optymalna dla rozdzielczości 64×64 — różnice ~+0.01 IoU.
4. **Forward correlation plateau 0.53** to istotne ograniczenie fizyczne
   (λ_fali ≈ 4·d_fantomu, reżim bliskiego pola, dyfrakcja) dla metod opartych
   o liniowy model promieniowy. MLP omija to ograniczenie, ucząc się mapowania
   bezpośrednio z danych — bez jawnego modelu fizycznego.
5. **Metody klasyczne i sieciowa rozwiązują różne wersje problemu.** Klasyczne:
   pełny problem odwrotny bez założeń o obrazie — limit ~0.245 IoU jest blisko
   granicy fizycznej wykonalności. MLP: wykorzystuje prior z rozkładu danych
   (zwarte dyski ~40 px), redukując zadanie do detekcji + lokalizacji — 0.973
   IoU. Kompromis: ogólność i interpretowalność vs moc uczenia z danych przy
   regularnej strukturze obiektów. Dla diagnostyki przemysłowej: gdy struktura
   wtrąceń jest regularna i dostępne są dane treningowe, uczenie nadzorowane
   wygrywa drastycznie; gdy nie — klasyczne są bezpieczniejsze, bo bez założeń.
6. **Postprocessing wygrał z adaptive segmentation w CURI** — niespodziewanie,
   ale tuning sam wybrał. Lekcja: pozwalać tunningowi wybierać między prostym
   a złożonym podejściem."""))

# ====================================================================== §12
CELLS.append(md(r"""## §12. Analizy uzupełniające (po audycie)

Sekcja domyka pytania metodyczne podniesione w audycie. Wszystkie wyniki
pochodzą z `experiments/extra_analyses.py`, który odtwarza predykcje na zbiorze
testowym z **zamrożonych** hiperparametrów (`phase4_summary.json`) i liczy
dodatkowe analizy. m_NULL estymowane jest wyłącznie z klasy 0 zbioru
treningowego (brak data leakage). Tu jedynie wczytujemy i wizualizujemy wyniki."""))

CELLS.append(code(r"""# §12.0 Wczytanie wyników analiz uzupełniających (regeneracja, jeśli brak).
import runpy
from IPython.display import Image, display

_ex_json = EXPERIMENTS_DIR / "extra_analyses.json"
if not _ex_json.exists() or FORCE_RECOMPUTE:
    runpy.run_path(str(EXPERIMENTS_DIR / "extra_analyses.py"), run_name="__main__")
EX = json.loads(_ex_json.read_text(encoding="utf-8"))
print("Sanity IoU (test, all):", EX["meta"]["iou_sanity_check"])
print("Źródło m_NULL:", EX["meta"]["m_null_source"])"""))

CELLS.append(md(r"""### 12.1 Istotność statystyczna przewagi BWTR — test Wilcoxona

Różnica średnich IoU (0,005) jest mała; sparowany test Wilcoxona na IoU
per próbka rozstrzyga, czy przewaga jest systematyczna, czy mieści się w szumie.
Klasę 0 (brak fantomów, IoU=0 dla obu metod) wykluczamy."""))

CELLS.append(code(r"""# §12.1 Tabela testu Wilcoxona BWTR vs CURI (ogólnie + per klasa).
_rows = []
for key, v in EX["wilcoxon_bwtr_vs_curi"].items():
    _rows.append({
        "grupa": key, "n": v["n"],
        "mediana Δ(IoU)": round(v["median_diff"], 4),
        "BWTR>/=/<CURI": f'{v["bwtr_wins"]}/{v["ties"]}/{v["curi_wins"]}',
        "p-value": None if v["p_value"] is None else round(v["p_value"], 4),
    })
df_wil = pd.DataFrame(_rows)
display(df_wil)
_p = EX["wilcoxon_bwtr_vs_curi"]["all_phantom_classes"]["p_value"]
print(f"Wniosek: przy p={_p:.3f} > 0,05 brak podstaw do uznania ogólnej przewagi BWTR")
print("nad CURI w IoU za istotną statystycznie — różnica mieści się w wariancji.")"""))

CELLS.append(md(r"""### 12.2 Detekcja liczby fantomów — macierz pomyłek

Praktyczna miara użyteczności: ile obiektów metoda widzi w sondzie. Liczbą
fantomów jest liczba komponentów spójnych maski (≥ próg px). Próg dobrano na
walidacji, maksymalizując średnią trafność detekcji liczby."""))

CELLS.append(code(r"""# §12.2 Macierz pomyłek liczby fantomów (próg z walidacji).
_conf = EX["phantom_count_confusion"]
print(f"Próg minimalnego komponentu (z walidacji): {_conf['min_size_px']} px")
for m in ("CURI", "BWTR", "Tikhonow"):
    print(f"  {m}: trafność detekcji liczby = {_conf['methods'][m]['count_accuracy']:.3f}")
display(Image(filename=str(EXPERIMENTS_DIR / "extra_confusion.png")))"""))

CELLS.append(md(r"""### 12.3 Entropia rekonstrukcji

Entropia Shannona histogramu wartości pikseli mierzy „rozproszenie" rekonstrukcji
ciągłej. Maski referencyjne są niemal binarne (entropia bliska 0); wszystkie
rekonstrukcje rozkładają masę na wiele poziomów (entropia rzędu kilku bitów)."""))

CELLS.append(code(r"""# §12.3 Entropia rekonstrukcji ciągłej vs maski referencyjne.
_ent = EX["image_entropy_bits"]
for m in ("CURI", "Tikhonow", "BWTR", "GT"):
    print(f"  {m:9s}: {_ent[m]['mean']:.3f} ± {_ent[m]['std']:.3f} bita")
display(Image(filename=str(EXPERIMENTS_DIR / "extra_entropy.png")))"""))

CELLS.append(md(r"""### 12.4 Czasy rekonstrukcji

Aspekt wdrożeniowy: czy metody nadają się do monitorowania procesu w czasie
zbliżonym do rzeczywistego. Pomiar czasu `predict()` na pojedynczej próbce
(po rozgrzewce, uśrednione po 100 próbkach testowych, CPU)."""))

CELLS.append(code(r"""# §12.4 Tabela czasów rekonstrukcji.
_t = EX["reconstruction_timing"]
df_time = pd.DataFrame([
    {"metoda": m, "ms/próbkę (śr.)": round(_t[m]["ms_per_sample_mean"], 3),
     "ms/próbkę (std)": round(_t[m]["ms_per_sample_std"], 3),
     "N": _t[m]["n_samples"]}
    for m in ("CURI", "Tikhonow", "BWTR")
])
display(df_time)
print("Wszystkie metody < 2 ms/próbkę — reżim odpowiedni dla monitorowania w czasie rzeczywistym.")"""))

CELLS.append(md(r"""### 12.5 Krzywa L doboru λ (BWTR)

Klasyczna wizualizacja kompromisu regularyzacji: norma rozwiązania ‖b‖₂ wobec
normy residuum ‖J·b − Δm‖₂ dla siatki λ. Pokazuje, że λ finalne leży w sensownym
regionie krzywej, niezależnie od kryterium uwarunkowania użytego do inicjalizacji."""))

CELLS.append(code(r"""# §12.5 Krzywa L — położenie λ finalnego.
_lc = EX["l_curve_bwtr"]
print(f"λ finalne = {_lc['lambda_final']:.2f}")
print(f"Szacowane kolano krzywej ≈ λ = {_lc['knee_lambda_estimate']:.2f}")
print(f"λ finalne w sąsiedztwie kolana (ten sam rząd wielkości): {_lc['final_near_knee']}")
display(Image(filename=str(EXPERIMENTS_DIR / "extra_lcurve.png")))"""))

CELLS.append(md(r"""### 12.6 Weryfikacja braku data leakage w m_NULL

Pomiar referencyjny m_NULL w produkcyjnym potoku (`phase4_benchmark.py`,
`extra_analyses.py`) estymowany jest **wyłącznie** z próbek klasy 0 zbioru
treningowego — próbki walidacyjne i testowe nie wpływają na referencję, więc
nie ma wycieku informacji z testu do kalibracji."""))

# ====================================================================== §13
CELLS.append(md(r"""## §13. Metoda sieciowa — MLP (uczenie nadzorowane)

### 13.1 Wprowadzenie

Metody klasyczne (§6–§8) rozwiązują problem odwrotny **jawnie**: budują model
fizyczny (macierz wrażliwości S), a obraz odzyskują, odwracając układ równań
z regularyzacją. MLP odwraca tę logikę — **uczy się mapowania Δm→obraz
bezpośrednio z par (pomiar, maska)**, bez jawnego modelu fizycznego.

Konsekwencja jest fundamentalna i uczciwie ją nazywamy: sieć gra w inną grę.
Wszystkie fantomy w danych to zwarte dyski o polu ~40 px (§13.5), więc model
nadzorowany może wyuczyć się **prioru kształtu** i zredukować zadanie z pełnej
rekonstrukcji 4096 pikseli do **detekcji + lokalizacji** obiektów o znanej
geometrii. Metody klasyczne tego prioru nie mają — rekonstruują dowolny obraz.
Sekcja §13.5 dowodzi, że poza priorem kształtu model faktycznie odczytuje
sygnał pomiarowy (a nie odtwarza zapamiętane wzorce), a §13.7 dyskutuje, co ten
kompromis oznacza w praktyce.

Protokół uczciwości: ten sam split 70/15/15 (rs=42) co metody klasyczne,
normalizacja wejścia (z-score) liczona **wyłącznie na train**, strojenie tylko
na walidacji, test dotknięty raz — w §10, razem ze wszystkimi metodami."""))

CELLS.append(md(r"""### 13.2 Architektura

Sieć gęsta wektor→obraz: wejściem jest 210 cech (górny trójkąt Δm = M − m_NULL
po standardowym preprocessingu outlierów — ten sam pipeline co CURI/BWTR),
wyjściem 4096 logitów pikseli obrazu 64×64.

Kluczowe decyzje:
- **z-score z train** — normalizacja z całości danych byłaby wyciekiem informacji;
  parametry (μ, σ) są atrybutami modelu i są aplikowane do val/test,
- **bias ostatniej warstwy = −4.0** — sigmoid(−4) ≈ 0.018 ≈ a priori gęstość
  wtrąceń (1.99% pikseli train); bez tego pierwsze epoki marnują się na
  sprowadzanie wyjścia z 0.5 do właściwej skali rzadkości,
- **sigmoid + próg 0.30** — tryb `raw` zwraca mapę prawdopodobieństw [0,1],
  tryb `segmented` binaryzuje progiem dobranym na walidacji (§13.3),
- implementacja: `ust_toolbox/reconstructors/neural.py`, kontrakt
  `BaseReconstructor` — sieć wpina się w benchmark §10 bez żadnych przeróbek."""))

CELLS.append(code(r"""# §13.2a Schemat architektury MLP (programatyczny).
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

fig, ax = plt.subplots(figsize=(13, 4.2))
ax.set_xlim(0, 13); ax.set_ylim(0, 4.2)
ax.axis("off")

def _box(x, y, w, h, color, lines, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                facecolor=color, edgecolor="black", lw=1.0, alpha=0.88))
    ax.text(x + w / 2, y + h / 2, "\n".join(lines), ha="center", va="center", fontsize=fs)

def _arrow(x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                 mutation_scale=16, lw=1.4, color="black"))

_y0, _h = 1.25, 1.7
_box(0.15, _y0, 1.65, _h, "#dbe9f6",
     ["WEJŚCIE", "wektor Δm", "(górny trójkąt)", "210 cech", "z-score (μ,σ z train)"])
_arrow(1.92, 2.42, _y0 + _h / 2)
_box(2.45, _y0, 1.95, _h, "#cfe3cf",
     ["Linear 210→512", "BatchNorm", "ReLU", "Dropout 0.3", "108 544 par."])
_arrow(4.52, 5.02, _y0 + _h / 2)
_box(5.05, _y0, 1.95, _h, "#cfe3cf",
     ["Linear 512→1024", "BatchNorm", "ReLU", "Dropout 0.3", "527 360 par."])
_arrow(7.12, 7.62, _y0 + _h / 2)
_box(7.65, _y0, 1.95, _h, "#f6e3c5",
     ["Linear 1024→4096", "(logity pikseli)", "bias init = −4.0", "4 198 400 par."])
_arrow(9.72, 10.22, _y0 + _h / 2)
ax.text(9.97, _y0 + _h / 2 + 0.34, "sigmoid", ha="center", fontsize=7.5, color="dimgray")
_box(10.25, _y0 + 1.0, 2.45, 0.8, "#e8d8ef",
     ["mapa prawdopodobieństw", "64×64 ∈ [0,1]  (tryb raw)"])
_box(10.25, _y0 - 0.25, 2.45, 0.8, "#e8d8ef",
     ["maska binarna 64×64", "(tryb segmented)"])
ax.add_patch(FancyArrowPatch((11.475, _y0 + 0.93), (11.475, _y0 + 0.62),
                             arrowstyle="-|>", mutation_scale=13, lw=1.2, color="black"))
ax.text(11.62, _y0 + 0.775, "próg 0.30", fontsize=7.5, color="dimgray", va="center")
ax.text(6.5, 3.85, "Architektura sieci MLP (wektor→obraz) — 4 834 816 parametrów",
        ha="center", fontsize=12, fontweight="bold")
ax.text(6.5, 0.32, "sigmoid(−4.0) ≈ 0.018 ≈ a priori gęstość wtrąceń (1.99% pikseli) — "
        "inicjalizacja biasu wyjścia zapobiega startowi od predykcji 0.5",
        ha="center", fontsize=8, style="italic", color="dimgray")
plt.show()
print("Hiperparametry finalnego modelu:", json.dumps(mlp.get_hyperparameters(), indent=2))"""))

CELLS.append(md(r"""### 13.3 Dobór hiperparametrów (ablacje na walidacji)

Każdy parametr ma uzasadnienie empiryczne — cztery ablacje (jedna zmienna naraz
wokół konfiguracji startowej), potem jawna weryfikacja interakcji per-parametrowych
optimów w kombinacji finalnej. Wszystko wyłącznie na walidacji.

| Parametr | Finalnie | Uzasadnienie |
|---|---|---|
| learning rate | 3·10⁻⁴ | optimum ablacji (0.936 vs 0.920 dla 10⁻³); 10⁻² destabilizuje, 10⁻⁴ nie dotrenowuje w 150 epokach |
| architektura | [512, 1024] (4.83M) | **płytsza > głębsza**: 0.974 vs 0.920 dla 9.04M; mapowanie Δm→pozycje dysków jest gładkie — głębokość przy 2990 próbkach utrudnia optymalizację |
| pos_weight | 1.0 (czyste BCE) | **heurystyka z gęstości (49.2) obalona empirycznie**: ważenie klasy pozytywnej zawyża prawdopodobieństwa (próg kompensacyjny rośnie 0.20→0.95) i premiuje recall kosztem precision, a IoU karze FP i FN symetrycznie; bias −4.0 sam zapobiega utknięciu w tle |
| dropout | 0.3 | trzy kandydatury kombinacji w paśmie 0.005 IoU (statystycznie nierozróżnialne) → wygrywa najmocniejsza regularyzacja (rozjazd 1.52 vs 2.23 bez dropoutu) |
| próg segmentacji | 0.30 | maksimum IoU na walidacji; wybór niewrażliwy — płaskie plateau 0.10–0.40 |
| weight_decay / batch / scheduler | 10⁻⁵ / 64 / StepLR(25, 0.5) | konfiguracja startowa; nie ablowane (drugorzędne przy early stoppingu) |

Dwie niespodzianki wymagają podkreślenia: (1) **pos_weight=1** — standardowa
heurystyka literaturowa „pos_weight = stosunek klas" nie przeniosła się na ten
problem, bo kryterium docelowe (IoU) jest symetryczne względem typów błędów;
(2) **płytkość > głębokość** — najlepsza architektura ma 2 warstwy ukryte,
nie 4, i 1.9× mniej parametrów niż konfiguracja startowa."""))

CELLS.append(code(r"""# §13.3a Wykresy ablacji (z cache CSV).
_lr = pd.read_csv(NEURAL_DIR / "ablation_mlp_lr.csv")
_dr = pd.read_csv(NEURAL_DIR / "ablation_mlp_dropout.csv")
_ar = pd.read_csv(NEURAL_DIR / "ablation_mlp_architecture.csv")
_pw = pd.read_csv(NEURAL_DIR / "ablation_mlp_pos_weight.csv")

fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))

ax = axes[0, 0]
ax.semilogx(_lr["lr"], _lr["iou_positives"], "o-", color="tab:blue")
ax.scatter([3e-4], _lr.loc[_lr["lr"] == 3e-4, "iou_positives"], s=130,
           facecolor="none", edgecolor="tab:green", lw=2.2, zorder=5, label="wybrane: 3·10⁻⁴")
ax.set_xlabel("learning rate"); ax.set_ylabel("IoU (z wtrąceniami, val)")
ax.set_title("(a) Learning rate"); ax.legend(fontsize=8.5)

ax = axes[0, 1]
_labels = ["[512,1024,\n2048,1024]\n9.04M", "[256,512,512]\n2.55M", "[512,1024]\n4.83M"]
_x = np.arange(3)
_bars = ax.bar(_x, _ar["iou_positives"], 0.55, color="tab:blue", alpha=0.85)
_bars[2].set_color("tab:green")
ax2 = ax.twinx()
ax2.plot(_x, _ar["overfit_ratio"], "D--", color="tab:red", label="rozjazd val/train")
ax2.set_ylabel("rozjazd val/train", color="tab:red")
ax2.tick_params(axis="y", colors="tab:red"); ax2.grid(False)
ax.set_xticks(_x); ax.set_xticklabels(_labels, fontsize=8)
ax.set_ylim(0.85, 1.0); ax.set_ylabel("IoU (z wtrąceniami, val)")
ax.set_title("(b) Architektura — płytsza [512,1024] wygrywa")
ax2.legend(fontsize=8.5, loc="upper left")

ax = axes[1, 0]
_pwx = [1.0, 25.0, 49.22, 100.0]
ax.plot(_pwx, _pw["iou_positives"], "o-", color="tab:blue")
ax.scatter([1.0], [_pw["iou_positives"].iloc[0]], s=130, facecolor="none",
           edgecolor="tab:green", lw=2.2, zorder=5, label="wybrane: 1.0")
ax.axvline(49.22, color="tab:red", ls=":", lw=1.4)
ax.text(49.22, _pw["iou_positives"].min() + 0.002,
        " heurystyka z gęstości\n (49.2) — suboptymalna", fontsize=8, color="tab:red")
ax.set_xlabel("pos_weight"); ax.set_ylabel("IoU (z wtrąceniami, val)")
ax.set_title("(c) pos_weight — czyste BCE (1.0) najlepsze"); ax.legend(fontsize=8.5)

ax = axes[1, 1]
ax.plot(_dr["dropout"], _dr["iou_positives"], "o-", color="tab:blue", label="IoU")
ax2 = ax.twinx()
ax2.plot(_dr["dropout"], _dr["overfit_ratio"], "D--", color="tab:red", label="rozjazd val/train")
ax2.set_ylabel("rozjazd val/train", color="tab:red")
ax2.tick_params(axis="y", colors="tab:red"); ax2.grid(False)
ax.set_xlabel("dropout"); ax.set_ylabel("IoU (z wtrąceniami, val)")
ax.set_title("(d) Dropout — kompromis IoU vs przeuczenie")
_h1, _l1 = ax.get_legend_handles_labels(); _h2, _l2 = ax2.get_legend_handles_labels()
ax.legend(_h1 + _h2, _l1 + _l2, fontsize=8.5, loc="center right")

fig.suptitle("Ablacje hiperparametrów MLP (walidacja; jedna zmienna naraz)")
plt.tight_layout()
plt.show()"""))

CELLS.append(code(r"""# §13.3b Krzywa progu segmentacji (z cache).
_thr = pd.read_csv(NEURAL_DIR / "ablation_mlp_threshold_curve.csv")
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.plot(_thr["threshold"], _thr["iou_positives"], "o-", color="tab:blue")
ax.axvspan(0.10, 0.40, color="tab:green", alpha=0.12, label="plateau 0.10–0.40")
_best = _thr.loc[_thr["iou_positives"].idxmax()]
ax.axvline(_best["threshold"], color="tab:green", ls="--",
           label=f"wybrane: {_best['threshold']:.2f} (IoU={_best['iou_positives']:.3f})")
ax.set_xlabel("Próg segmentacji"); ax.set_ylabel("IoU (z wtrąceniami, walidacja)")
ax.set_title("Dobór progu segmentacji MLP — płaskie plateau, wybór niewrażliwy")
ax.legend(fontsize=9)
plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""### 13.4 Trening

Adam (lr=3·10⁻⁴, weight_decay=10⁻⁵), batch 64, maks. 150 epok z early stoppingiem
(patience=20) na stracie walidacyjnej liczonej **tylko na próbkach z wtrąceniami**
— puste próbki Data0 są trywialne i dominując średnią maskowałyby moment, w którym
sieć przestaje się poprawiać. Seed 42 (numpy + torch). Trening: 234 s na CPU,
jednorazowy (model w cache `mlp_final.pt`)."""))

CELLS.append(code(r"""# §13.4a Krzywe uczenia finalnego modelu (z cache historii).
_hist = json.loads((NEURAL_DIR / "mlp_final_history.json").read_text(encoding="utf-8"))
_train = np.array(_hist["train_loss"]); _val = np.array(_hist["val_loss"])
_bestep = _hist["best_epoch"]; _ep = np.arange(len(_train))

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
ax = axes[0]
ax.plot(_ep, _train, label="strata treningowa (BCE)", color="tab:blue")
ax.plot(_ep, _val, label="strata walidacyjna (próbki z wtrąceniami)", color="tab:orange")
ax.axvline(_bestep, color="tab:green", ls="--", lw=1.2, label=f"najlepsza epoka ({_bestep})")
ax.axvspan(_bestep, len(_train) - 1, color="gray", alpha=0.12)
ax.text(0.985, 0.55, "okno\npatience=20\n(early stopping)", ha="right", va="center",
        fontsize=8, color="dimgray", transform=ax.transAxes)
ax.set_xlabel("Epoka"); ax.set_ylabel("Strata BCE"); ax.set_yscale("log")
ax.set_title("Straty treningowa i walidacyjna"); ax.legend(fontsize=8.5)

ax = axes[1]
_ratio = _val / _train
ax.plot(_ep, _ratio, color="tab:purple")
ax.axvline(_bestep, color="tab:green", ls="--", lw=1.2, label=f"najlepsza epoka ({_bestep})")
ax.axhline(_ratio[_bestep], color="tab:purple", ls=":", lw=1.0,
           label=f"rozjazd w najlepszej epoce: {_ratio[_bestep]:.2f}")
ax.set_xlabel("Epoka"); ax.set_ylabel("strata wal. / strata tren.")
ax.set_title("Rozjazd train/val — kontrolowane przeuczenie")
ax.legend(fontsize=8.5, loc="lower right")
fig.suptitle("Przebieg uczenia finalnego modelu MLP")
plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""### 13.5 Weryfikacja uczciwości

Wynik 0.973 IoU na teście wymaga dowodu, że to **rekonstrukcja z sygnału,
a nie zapamiętanie rozkładu wtrąceń**. Pięć linii dowodowych:

1. **Brak przecieku danych**: tylko 1 z 588 unikalnych masek walidacyjnych
   występuje też w train; wspólnych pomiarów — zero. Normalizacja i m_NULL
   liczone wyłącznie z train.
2. **Generalizacja val→test**: IoU 0.977 (val) → 0.973 (test) — spadek 0.004.
   Model przeuczony pamięciowo zawaliłby się na nowych danych.
3. **Per klasa — najrzadsza klasa najlepsza**: klasa 1 (77 próbek w całym
   zbiorze) ma IoU 0.996 na walidacji — wyżej niż częsta klasa 2 (0.987)
   i klasa 3 (0.945). Model „zgadujący typowe układy" zawaliłby się właśnie
   na rzadkich. Trudność rośnie z liczbą fantomów (nakładanie śladów
   w 210 pomiarach), nie z rzadkością klasy.
4. **Test prioru (wejścia degeneracyjne, §13.5b)**: czyste m_NULL → predykcja
   pusta; szum o amplitudzie Δm → pusta segmentacja; permutacja cech realnej
   próbki (niszczy strukturę par czujników, zachowuje statystykę wartości) →
   sygnał stłumiony; skalowanie sygnału ×0.5/×2 → identyczna rekonstrukcja
   (model czyta wzorzec opóźnień, nie amplitudę — fizycznie poprawnie).
5. **Prior kształtu nazwany wprost**: fantomy w GT to niemal identyczne dyski
   (mediana pola 40 px, IQR 39–41). Sieć uczy się tego prioru — kształt
   rysowanych obiektów jest zawsze dyskiem — ale **czy i gdzie** rysuje,
   dyktuje sygnał. To legalna przewaga uczenia nadzorowanego, nie artefakt.

Uczciwy rewers: na teście w klasie 1 (n=11) model ma 10 rekonstrukcji
perfekcyjnych i **1 całkowity miss** (IoU=0 — dysk postawiony >7 px od celu),
stąd średnia 0.909. Tryby porażki (§13.5a) to scalanie stykających się
fantomów i przesunięcia 2–4 px — typowe dla detekcji, nie dla odtwarzania
z pamięci."""))

CELLS.append(code(r"""# §13.5a Najtrudniejsze próbki testowe dla MLP (najniższe IoU).
from ust_toolbox.evaluation.metrics import iou_per_sample

_masks_te = dataset.masks[test_idx]
_mlp_seg_te = mlp.predict_batch(M_clean[test_idx], mode="segmented").astype(np.float64)
_mlp_raw_te = mlp.predict_batch(M_clean[test_idx], mode="raw")
_pos = _masks_te.sum(axis=(1, 2)) > 0
_pos_idx = np.where(_pos)[0]
_iou_v = iou_per_sample(_masks_te[_pos], _mlp_seg_te[_pos])
_order = np.argsort(_iou_v)
_hardest = _pos_idx[_order[:6]]
_bwtr_seg_hard = bwtr.predict_batch(M_clean[test_idx][_hardest], mode="segmented")

fig, axes = plt.subplots(6, 4, figsize=(11, 16))
_cols = ["GT", "MLP raw", "MLP segmented", "BWTR segmented"]
for r, ti in enumerate(_hardest):
    _imgs = [_masks_te[ti], _mlp_raw_te[ti], _mlp_seg_te[ti], _bwtr_seg_hard[r]]
    for c, img in enumerate(_imgs):
        axes[r, c].imshow(img, cmap="hot" if c == 1 else "gray", vmin=0, vmax=1)
        axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        if r == 0:
            axes[r, c].set_title(_cols[c], fontsize=11)
    axes[r, 0].set_ylabel(
        f"klasa {int(dataset.n_phantoms[test_idx][ti])}\nIoU={_iou_v[_order[r]]:.2f}",
        fontsize=9)
fig.suptitle("Najtrudniejsze próbki testowe dla MLP — tryby porażki: scalanie "
             "stykających się fantomów, przesunięcia, pominięcia", y=1.001)
plt.tight_layout()
plt.show()"""))

CELLS.append(code(r"""# §13.5b Test prioru — odpowiedź MLP na wejścia degeneracyjne.
_triu = np.triu_indices(21, k=1)

def _unflatten(vec, m_null_ref):
    d = np.zeros((21, 21)); d[_triu] = vec; d[(_triu[1], _triu[0])] = vec
    return m_null_ref + d

_rng = np.random.default_rng(RANDOM_STATE)
_delta_te = flatten_measurement(M_clean[test_idx] - mlp.m_null)
_sigma_f = _delta_te.std(axis=0)
_cls3 = _pos_idx[dataset.n_phantoms[test_idx][_pos_idx] == 3]
_iou_c3 = _iou_v[np.isin(_pos_idx, _cls3)]
_ref = int(_cls3[np.argsort(np.abs(_iou_c3 - np.median(_iou_c3)))[0]])
_d_ref = flatten_measurement(M_clean[test_idx][_ref] - mlp.m_null)

_degen = {
    "m_NULL (pusty sygnał)": mlp.m_null.copy(),
    "szum o amplitudzie Δm": _unflatten(_rng.normal(0.0, _sigma_f), mlp.m_null),
    "szum 2× amplituda": _unflatten(_rng.normal(0.0, 2.0 * _sigma_f), mlp.m_null),
    "permutacja cech": _unflatten(_rng.permutation(_d_ref), mlp.m_null),
    "próbka ref. ×1": _unflatten(_d_ref, mlp.m_null),
    "sygnał ×0.5": _unflatten(0.5 * _d_ref, mlp.m_null),
    "sygnał ×2": _unflatten(2.0 * _d_ref, mlp.m_null),
}
fig, axes = plt.subplots(2, len(_degen) + 1, figsize=(22, 6))
axes[0, 0].imshow(_masks_te[_ref], cmap="gray", vmin=0, vmax=1)
axes[0, 0].set_title("GT próbki ref.", fontsize=9)
axes[0, 0].axis("off"); axes[1, 0].axis("off")
for c, (name, M_deg) in enumerate(_degen.items(), start=1):
    _raw = mlp.predict(M_deg, mode="raw"); _seg = mlp.predict(M_deg, mode="segmented")
    axes[0, c].imshow(_raw, cmap="hot", vmin=0, vmax=1)
    axes[0, c].set_title(f"{name}\n(seg: {int(_seg.sum())} px)", fontsize=8.5)
    axes[1, c].imshow(_seg, cmap="gray", vmin=0, vmax=1)
    axes[0, c].axis("off"); axes[1, c].axis("off")
fig.suptitle("Test prioru MLP — wejścia degeneracyjne (góra: raw, dół: segmented). "
             "Bez sygnału i przy szumie 1×Δm model nie rysuje nic; permutacja cech "
             "tłumi odpowiedź; skalowanie ×0.5/×2 jej nie zmienia.", y=1.02)
plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""### 13.6 Wyniki na zbiorze testowym

Pełne porównanie z metodami klasycznymi — §10 (tabela, wykres, Wilcoxon,
galeria). Tu podsumowanie samego MLP:"""))

CELLS.append(code(r"""# §13.6a Metryki MLP na teście per klasa + spójność val→test (z cache).
_mlp_rows = df_results[df_results.method == "MLP"][
    ["n_phantoms_class", "iou", "dice", "ssim", "mse", "phantom_error", "n_samples"]
].round(4)
display(_mlp_rows)
_c = _bench["mlp_val_vs_test"]
print(f"IoU (z wtrąceniami): walidacja {_c['val_iou_positives']:.4f} → "
      f"test {_c['test_iou_positives']:.4f} (spadek {_c['val_iou_positives']-_c['test_iou_positives']:.4f})")
print("Czasy:", {m: f"fit {v['fit_time_s']:.0f}s, predykcja {v['inference_per_sample_ms']:.2f} ms/próbkę"
                 for m, v in _bench["times"].items() if m in ("BWTR", "MLP")})"""))

CELLS.append(md(r"""### 13.7 Interpretacja

**Kompromis ogólność vs prior.** Metody klasyczne rozwiązują pełny problem
odwrotny — odzyskują dowolny obraz bez założeń o jego strukturze — i płacą za
tę ogólność limitem ~0.245 IoU, bliskim fizycznej granicy wykonalności
(plateau forward correlation 0.53, §4.8). MLP rezygnuje z ogólności: uczy się
z danych, że obrazy to zwarte dyski, i wykorzystuje ten prior do redukcji
zadania. W zamian dostaje 0.973 IoU — ale wynik jest **warunkowy względem
rozkładu danych treningowych**. Na obiekcie o innym kształcie wtrąceń model
wymaga retreningu; metody klasyczne zadziałają bez zmian.

**Odwrócony profil kosztów.** Klasyczne metody nie mają treningu (fit = sekundy),
ale każda predykcja rozwiązuje układ równań. MLP płaci raz (234 s treningu),
po czym inferencja jest najszybsza ze wszystkich realnych metod (0.10 ms/próbkę,
2× szybciej niż BWTR). W scenariuszu monitorowania ciągłego ten profil jest
korzystny.

**Wniosek dla diagnostyki przemysłowej**: gdy struktura wtrąceń jest regularna
i dostępne są dane treningowe z wiarygodnym ground truth, uczenie nadzorowane
dominuje. Gdy rozkład obiektów jest nieznany lub zmienny — metody klasyczne
pozostają bezpieczniejszym wyborem, bo nie zakładają niczego o obrazie.

---

**Koniec notebooka.** Pełny pipeline od surowych danych do oceny czterech metod:
~3 min runtime z cache'em. Wszystkie artefakty (CSV, PNG, JSON) zachowane
w `experiments/` — czytelne także bez uruchamiania notebooka."""))


TOC_PLACEHOLDER = "__TOC_PLACEHOLDER__"
_HEADER_RE = re.compile(r"^##\s+§(\d+)\.\s*(.+)$")


def collect_section_headers(cells: list[dict]) -> list[tuple[int, str]]:
    """Zbiera nagłówki sekcji głównych (## §N. Tytuł) w kolejności wystąpienia.

    Jedyne źródło prawdy dla spisu treści — spis generowany jest stąd, więc
    nie może się rozjechać ze strukturą notebooka (lekcja z §12).
    """
    headers: list[tuple[int, str]] = []
    for c in cells:
        first = "".join(c["source"]).split("\n", 1)[0]
        m = _HEADER_RE.match(first)
        if m:
            headers.append((int(m.group(1)), m.group(2).strip()))
    return headers


def build_toc_table(headers: list[tuple[int, str]]) -> str:
    """Buduje tabelę markdown spisu treści z zebranych nagłówków."""
    lines = ["| Sekcja | Zawartość |", "|---|---|"]
    for num, title in headers:
        lines.append(f"| §{num} | {title} |")
    return "\n".join(lines)


def inject_toc(cells: list[dict]) -> list[tuple[int, str]]:
    """Podmienia placeholder spisu na wygenerowaną tabelę. Zwraca nagłówki.

    Weryfikuje: (1) placeholder istnieje dokładnie raz, (2) numeracja sekcji
    jest ściśle rosnąca bez luk i duplikatów — inaczej przerywa build.
    """
    headers = collect_section_headers(cells)
    nums = [n for n, _ in headers]
    if nums != sorted(set(nums)) or nums != list(range(1, len(nums) + 1)):
        raise ValueError(f"Numeracja sekcji rozjechana (luka/duplikat/kolejność): {nums}")

    table = build_toc_table(headers)
    hits = [c for c in cells if TOC_PLACEHOLDER in "".join(c["source"])]
    if len(hits) != 1:
        raise ValueError(f"Oczekiwano dokładnie 1 placeholdera spisu, znaleziono {len(hits)}")
    cell = hits[0]
    cell["source"] = "".join(cell["source"]).replace(TOC_PLACEHOLDER, table)
    return headers


def main() -> None:
    headers = inject_toc(CELLS)

    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
    }
    nbf.write(nb, NB_PATH)
    print(f"Zapisano: {NB_PATH}")
    print(f"Liczba komórek: {len(CELLS)} (kod: {sum(1 for c in CELLS if c.cell_type=='code')}, "
          f"markdown: {sum(1 for c in CELLS if c.cell_type=='markdown')})")
    print(f"Spis treści wygenerowany z {len(headers)} nagłówków sekcji:")
    for num, title in headers:
        print(f"  §{num}: {title}")


if __name__ == "__main__":
    main()
