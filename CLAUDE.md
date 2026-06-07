# Projekt 1: Rekonstrukcja tomogramów UST

Rekonstrukcja obrazu 64×64 z pomiarów ToF 21-czujnikowej sondy ultradźwiękowej. Trzy metody: **CURI** (baseline z Wykładu 2), **Tikhonow** (baseline), **BWTR** (metoda główna z Wykładu 3, autorska metoda prowadzącego). Trójka studentów, przedmiot SIB 506 53 05. Język komentarzy i raportu: polski.

## Stack

- Python **3.11+** (match-case, modern typing — NIE 3.9)
- numpy 1.26+, scipy 1.12+ (DCT, linalg)
- pandas 2.x (wczytywanie CSV)
- scikit-image 0.22+ (SSIM, filtry, morfologia)
- matplotlib 3.8+, seaborn 0.13+
- jupyter, pytest

## DO NOT

- **DO NOT używać sieci neuronowych** (PyTorch, TensorFlow, Keras, JAX). Projekt 1 to metody klasyczne. NN są w Projektach 2 i 3.
- **DO NOT mieszać logiki z notebookiem.** Cała logika w `ust_toolbox/`. Notebook tylko importuje, woła, wizualizuje wyniki.
- **DO NOT hardcodować ścieżek do danych.** Ścieżka przez argument konstruktora `USTDataset(data_dir=...)`. Toolbox ma działać z każdej lokalizacji.
- **DO NOT modyfikować plików w `/mnt/user-data/uploads/`** — read-only.
- **DO NOT robić `train_test_split` losowy.** Stratyfikacja po `n_fantomów` (Data0/1/2/3) ze względu na silne niezbalansowanie (361/77/2835/999).
- **DO NOT czytać plików `.mat`.** To dane CWRU dla Projektu 3, nie naszego.
- **DO NOT puszczać surowych pomiarów do rekonstrukcji.** Outliery (>300 ms, max obserwowany 32021 ms) MUSZĄ być obsłużone preprocessingiem przed każdą metodą.
- **DO NOT zakładać symetrii macierzy 21×21.** Asymetria ~2 ms jest realna (różnice elektroniki). Decyzja per metoda — uśrednić czy nie.
- **DO NOT używać L-curve ani cross-validation do doboru λ.** Zgodnie z Wykładem 2: dobór przez współczynnik uwarunkowania `C(λ) = (λ_max + λ) / (λ_min + λ)`.

## Konwencje

- **Każdy rekonstruktor dziedziczy po `BaseReconstructor`** (`@ust_toolbox/reconstructors/base.py`). Interfejs: `fit(M, I)`, `predict(M) -> tomogram`, `predict_batch(M_batch)`, `get_hyperparameters() -> dict`. Bez tego nie da się uruchomić pętli porównawczej w notebooku.
- **Shape'y w API publicznym**: pomiary `(K, 21, 21)`, obrazy `(K, 64, 64)`. Spłaszczanie do wektora — tylko wewnątrz metod, nigdy w sygnaturach.
- **Maski binaryzujemy.** Wartości `2` w Data2/Data3 to nakładanie fantomów (47 + 24 pikseli w całym zbiorze, pomijalne). `mask = (im > 0).astype(float)`.
- **Pipeline preprocessingu zawsze ten sam**: imputacja symetryczna outlierów (`M[A,B] := M[B,A]` jeśli `M[A,B] > 300`), potem fallback clip do 300. Stosowane jednolicie dla CURI/Tikhonow/BWTR — uczciwe porównanie.
- **`m_NULL` = średnia z 361 próbek Data0**, Δm = M - m_NULL. Liczone raz, cache'owane.
- **Domyślne hiperparametry BWTR**: bloki 8×8, 3 współczynniki DCT (zgodnie z Wykładem 3, daje 3·64 = 192 niewiadomych przy 210 pomiarach → układ nadokreślony). Ablacje: 1/3/6 współczynników, bloki 4×4/8×8/16×16.
- **Komentarze i docstringi po polsku.** Terminologia z wykładów: „macierz wrażliwości", „problem prosty/odwrotny", „mapy wrażliwości".
- **Type hinty obowiązkowe w API publicznym** toolboxa, opcjonalne w implementacji.
- **Każda metoda testowana w izolacji**: `pytest tests/test_curi.py`, `test_tikhonov.py`, `test_bwtr.py`.

## Czego NIE używamy

- NIE: PyTorch, TensorFlow, Keras, JAX (patrz DO NOT)
- NIE: ASTRA toolbox, EIDORS, TIGRE — wszystkie metody piszemy od zera. Cel kursu to zrozumienie, nie wywołanie cudzej biblioteki.
- NIE: OpenCV — scikit-image wystarczy do filtrów i morfologii
- NIE: MLflow, W&B, comet — log eksperymentów do CSV/JSON w `experiments/`
- NIE: pickle do serializacji — JSON dla hiperparametrów, joblib tylko jeśli konieczne
- NIE: gradient descent, Adam, optimizery iteracyjne — wszystko closed-form (Tikhonow ma analityczne rozwiązanie)

## Pliki referencyjne

- Wykład 2 (CURI, Tikhonow): `/mnt/project/Wykład_2_Metoda_CURI.pdf`
- Wykład 3 (BWTR): `/mnt/project/Wykład_3_Metoda_BWTR_in_progress.pdf`
- Dane: `/mnt/user-data/uploads/Data{0,1,2,3}{im,meas}.csv` (4272 próbek total)
- Interfejs rekonstruktora: `@ust_toolbox/reconstructors/base.py`
- Geometria sondy (21 czujników na okręgu): `@ust_toolbox/physics/geometry.py`

## Deliverables

1. `ust_toolbox/` — pakiet biblioteczny (path-independent)
2. `eksperymenty.ipynb` — notebook narracyjny
3. `raport.pdf` — 10–15 stron, sekcje wg planu projektu

Trzy artefakty. Koniec.

## Stan

Fundament fizyczny (macierz wrażliwości `S ∈ ℝ^{210×4096}`) jest pierwszym krokiem do walidacji. Bez działającego forward modelu — żadna z trzech metod nie ruszy. Kryterium akceptacji: `corr(S·I_m + m_NULL, M_real) > 0.9` na próbkach Data1.