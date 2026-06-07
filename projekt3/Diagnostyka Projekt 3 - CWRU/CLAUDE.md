# CLAUDE.md — Projekt 3: Klasyfikacja uszkodzeń łożysk (CWRU)

> Reguły projektowe dla Claude Code. Czytaj zawsze przed wykonaniem prompta.

---

## 1. Kontekst projektu

**Przedmiot**: Zastosowanie Sieci Neuronowych w Diagnostyce Przemysłowej (SIB 506 53 05)
**Projekt nr**: 3 (z trzech składowych przedmiotu)
**Zespół**: Przemysław Kobylas, Kornel Smoliński, Mikołaj Roszczenko
**Cel**: klasyfikacja wieloklasowa uszkodzeń łożysk na podstawie sygnałów drganiowych z bazy CWRU (Case Western Reserve University Bearing Data Center).

### Źródło danych
- URL: https://engineering.case.edu/bearingdatacenter/download-data-file
- Format: pliki MATLAB (`.mat`)
- Częstotliwość próbkowania: **12 kHz** (decyzja projektowa — patrz §2.3)
- Sygnał: **DE (drive end)** — pomiar przyspieszenia z drive end

### Wymagania prowadzącego (cytaty z odpowiedzi 15.05.2026)
1. **Klasyfikacja wieloklasowa** — nie binarna („najlepiej wieloklasowo")
2. **Klasa = typ × rozmiar uszkodzenia** — każda kombinacja jako oddzielna klasa
3. **Trening na wszystkich obciążeniach** — uniwersalny model (NIE na 0HP jeśli jedno)
4. **Ablacja z obciążeniem na wejściu** — porównanie modelu z/bez info o HP („byłoby ciekawe")
5. **Ewaluacja**: confusion matrix + 5 podstawowych statystyk
6. **Forma**: **jeden notebook** z opisem architektury i raportem wyników. Nie toolbox. Nie PDF.

---

## 2. Decyzje projektowe (NIE zmieniać bez zgody zespołu)

### 2.1. Klasy — 10 klas

```
0: Normal              (zdrowe łożysko)
1: IR007  (Inner Race  0.007")
2: IR014  (Inner Race  0.014")
3: IR021  (Inner Race  0.021")
4: B007   (Ball        0.007")
5: B014   (Ball        0.014")
6: B021   (Ball        0.021")
7: OR007  (Outer Race  0.007")
8: OR014  (Outer Race  0.014")
9: OR021  (Outer Race  0.021")
```

**NIE dodawać** rozmiaru 0.028" — istnieje tylko dla IR i Ball, łamie symetrię.
**Outer Race**: agregujemy trzy pozycje (godziny 3, 6, 12) w jedną klasę per rozmiar.

### 2.2. Obciążenia — wszystkie

Trenujemy na **wszystkich czterech** obciążeniach (0 HP, 1 HP, 2 HP, 3 HP). Każda kombinacja klasa × HP to oddzielny plik `.mat`.

**Sumarycznie:** 10 klas × 4 HP = **~40 plików** (faktyczna liczba zależy od dostępności w bazie CWRU — niektóre kombinacje mogą mieć dwa pliki, np. dla różnych pozycji OR).

### 2.3. Preprocessing — okna 2048 próbek

- **Rozmiar okna**: 2048 próbek (~170 ms przy 12 kHz)
- **Overlap**: 50% (krok 1024 próbek)
- **Normalizacja**: per-window standardyzacja (mean=0, std=1)

**Uzasadnienie rozmiaru**: 2048 punktów daje rozdzielczość FFT ≈ 6 Hz przy 12 kHz, wystarczającą do wykrycia częstotliwości charakterystycznych łożysk (BPFI, BPFO, BSF).

### 2.4. Podział danych — Leave-One-Load-Out CV

Z powodu struktury datasetu CWRU (4 pliki per klasa, po jednym na obciążenie 0/1/2/3 HP) klasyczny per-recording split 70/15/15 daje puste val/test dla większości klas (8 z 10). Zastosowano protokół **Leave-One-Load-Out (LOLO) Cross-Validation**:

- **4 foldy**: każdy fold testuje na innym obciążeniu, trenuje na pozostałych trzech
  - Fold 1: train HP={1,2,3}, test HP={0}
  - Fold 2: train HP={0,2,3}, test HP={1}
  - Fold 3: train HP={0,1,3}, test HP={2}
  - Fold 4: train HP={0,1,2}, test HP={3}
- **Walidacja (dla early stopping CNN, tuningu RF)**: ostatnie 10% okien z każdego pliku trenującego — wycięte czasowo, żeby val nie wyciekał z testem ani głównym treningiem
- **Per-recording**: split na poziomie plików (file_id), nie okien — brak data leakage
- **Wyniki**: raportowane jako średnia ± std z 4 foldów

`random_state = 42` (deterministyczny przydział okien na val w obrębie pliku).

Ten protokół jest standardem ewaluacji w literaturze CWRU (Smith & Randall 2015) i bezpośrednio testuje uniwersalność modelu względem obciążenia, czego wymagał prowadzący.

### 2.5. Metody klasyfikacji — dwie

**Method 1: Klasyczny ML (baseline)**
- Cechy ręczne per okno (~30 cech):
  - **Czasowe** (8): mean, std, RMS, peak, kurtosis, skewness, crest factor, shape factor
  - **Częstotliwościowe FFT** (5 pasm): energia w 0–1, 1–2, 2–3, 3–4, 4–6 kHz
  - **Charakterystyczne łożysk** (3): amplituda przy BPFI, BPFO, BSF (z envelope analysis)
  - **Envelope** (8): statystyki obwiedni Hilberta
  - **Spektrogram** (6): statystyki STFT
- **Klasyfikator**: Random Forest (n_estimators=200, max_depth=20)
- **Plus alternatywa**: XGBoost (do porównania w ablacji)

**Method 2: CNN 1D (metoda główna)**
- Wejście: surowe okno 2048 × 1
- Architektura:
  ```
  Conv1D(16, kernel=64, stride=4) + BatchNorm + ReLU + MaxPool(2)
  Conv1D(32, kernel=32, stride=2) + BatchNorm + ReLU + MaxPool(2)
  Conv1D(64, kernel=16, stride=2) + BatchNorm + ReLU + MaxPool(2)
  Conv1D(128, kernel=8, stride=1) + BatchNorm + ReLU + AdaptiveAvgPool
  Dropout(0.5) + Linear(64) + ReLU + Linear(10)
  ```
- **Liczba parametrów docelowa**: < 500k (lekka sieć, szybki trening)
- **Trening**: Adam (lr=1e-3), batch_size=64, epochs=50 z early stopping (patience=8)
- **Loss**: CrossEntropyLoss z class_weight (kompensacja niezbalansowania)

### 2.6. Ablacja z obciążeniem (CNN+HP)

Drugi wariant CNN: **CNN+HP**
- Wejście: surowe okno 2048 × 1 **plus** wartość HP (0/1/2/3) jako dodatkowa cecha
- Architektura: po warstwie AdaptiveAvgPool dodajemy concat z embedingiem HP (Embedding(4, 8))
- Reszta jak w 2.5

Porównanie CNN vs CNN+HP → tabela w raporcie → „informacja o obciążeniu podnosi accuracy o X%".

### 2.7. Ewaluacja — confusion matrix + 5 statystyk

Wymagane przez prowadzącego, NIE pomijać:

1. **Accuracy** (overall)
2. **Balanced Accuracy** (kompensacja niezbalansowania klas)
3. **Macro-F1** (uśredniona F1 po klasach, każda klasa równa waga)
4. **Macro-Precision**
5. **Macro-Recall**

Plus:
- **Confusion matrix** (10×10) jako heatmap
- **Per-class F1** (tabela z wynikami per każda z 10 klas)
- **Curva uczenia** dla CNN (train/val loss + accuracy per epoka)

### 2.8. Framework

**PyTorch** (nie TensorFlow).

Powód: czytelniejszy kod, łatwiejszy debugging, lepsza diagnostyka w notebooku.

### 2.9. Reproducibility

```python
RANDOM_STATE = 42
torch.manual_seed(42)
np.random.seed(42)
```

W notebooku — pierwsza komórka konfiguracyjna ustawia wszystkie seedy.

---

## 3. Forma deliverable

### 3.1. Jeden notebook `projekt3_cwru.ipynb`

**WSZYSTKO** w jednym pliku. Bez osobnego toolboxa. Bez raportu PDF. Bez biblioteki `cwru_toolbox`.

Funkcje pomocnicze mogą być w jednym dodatkowym pliku `utils.py` jeśli notebook robi się za długi (> 100 komórek). Ale preferowane: wszystko inline w notebooku.

### 3.2. Struktura notebooka (~60-80 komórek)

```
§1. Tytuł, autorzy, opis (3 komórki MD)
§2. Setup (importy, seedy, ścieżki) (2 komórki kodu)
§3. Ładowanie danych (5 komórek)
    - Pobranie/lokalizacja plików .mat
    - Parser .mat → dict {klasa, HP, sygnał}
    - Wizualizacja kilku surowych sygnałów (po jednej z każdej klasy)
§4. Preprocessing (5 komórek)
    - Okienkowanie 2048 z overlap 50%
    - Stratyfikowany split per-recording
    - Tabela podziału klas × HP × split
§5. Metoda 1 — Random Forest (10 komórek)
    - Ekstrakcja cech (czasowe + FFT + envelope)
    - Trening RF
    - Ewaluacja (5 metryk + confusion matrix)
§6. Metoda 2 — CNN 1D (12 komórek)
    - Architektura (kod)
    - Trening z early stopping
    - Curva uczenia
    - Ewaluacja
§7. Ablacja CNN+HP (5 komórek)
    - Architektura z HP
    - Trening
    - Porównanie z CNN bez HP
§8. Porównanie metod (5 komórek)
    - Tabela: RF vs CNN vs CNN+HP
    - Confusion matrices obok siebie
    - Per-class F1
§9. Wnioski (3 komórki MD)
§10. Bibliografia (1 komórka MD)
```

### 3.3. Wymagania techniczne notebooka

- **Reproducibility**: `Restart Kernel & Run All` musi działać od początku do końca
- **Czas wykonania**: < 30 minut (CNN trening ~15 min na CPU, ~3 min na GPU)
- **Cache**: trenowane modele i cechy zapisywane do `cache/`, ładowane jeśli istnieją (flaga `FORCE_RETRAIN=False`)
- **Zewnętrzne pliki**: tylko `cwru_data/*.mat` (input) + `cache/*.pkl, *.pt` (intermediate)
- **Brak ścieżek absolutnych** — wszystkie relative do notebooka

---

## 4. Struktura katalogów projektu

```
projekt3_cwru/
├── projekt3_cwru.ipynb          # GŁÓWNY DELIVERABLE
├── utils.py                     # opcjonalne — jeśli notebook się rozrasta
├── cwru_data/                   # pobrane pliki .mat (gitignore)
│   ├── normal/
│   │   ├── normal_0hp.mat
│   │   ├── normal_1hp.mat
│   │   ├── ...
│   ├── inner_race/
│   ├── ball/
│   └── outer_race/
├── cache/                       # wytrenowane modele, cechy (gitignore)
│   ├── features_rf.pkl
│   ├── model_cnn.pt
│   ├── model_cnn_hp.pt
│   └── splits.pkl
├── README.md                    # krótka instrukcja uruchomienia
├── requirements.txt
└── .gitignore
```

---

## 5. Etyka eksperymentalna (zasady metodologiczne)

### 5.1. NIE dotykać zbioru testowego do końca

Tuning hiperparametrów wyłącznie na zbiorze walidacyjnym. Test używany RAZ — w sekcji §8 do finalnej ewaluacji. Każde inne użycie = data snooping.

### 5.2. Per-recording split (NIE per-window)

Krytyczne dla uniknięcia data leakage. Patrz §2.4.

### 5.3. Class weights w CrossEntropyLoss

Zbiór jest niezbalansowany (klasa Normal może mieć inny rozkład niż uszkodzenia). Używamy `class_weight = 1 / sqrt(class_count)` lub `compute_class_weight('balanced', ...)` z sklearn.

### 5.4. Brak augmentacji w fazie 1

Nie augmentujemy danych w pierwszej iteracji projektu. Augmentacja (np. jitter, time-shift) to potencjalne rozszerzenie w „Dalsze prace", nie część głównej metody.

### 5.5. Raportowanie uczciwe

W tabelach końcowych: średnia i odchylenie standardowe z **co najmniej 3 niezależnych runów CNN** (różne seedy). Inaczej wynik zależy od szczęścia inicjalizacji.

---

## 6. Sytuacje, w których MUSISZ pytać

- Brakuje plików `.mat` w `cwru_data/` — STOP, raportuj
- Klasa ma < 30 okien po preprocessing — STOP, raportuj
- Accuracy walidacji > 99,5% po jednej epoce — podejrzenie data leakage, STOP
- Któraś z 5 metryk w tabeli ma `NaN` — STOP
- Notebook po `Restart + Run All` nie wykonuje się w < 30 min — STOP, raportuj
- Hiperparametry CNN powodują OOM (out of memory) — zaproponuj redukcję, NIE zmieniaj samodzielnie

---

## 7. Sytuacje, w których możesz działać autonomicznie

- Modyfikacja wizualizacji (kolory, rozmiar, etykiety)
- Dodanie dodatkowych metryk informacyjnych (poza wymaganymi 5)
- Reorganizacja kolejności komórek dla czytelności
- Dodanie komentarzy w kodzie
- Naprawa bezpiecznych literówek w markdownie

---

## 8. Co NIE robić

- **NIE pisz toolboxa** (`cwru_toolbox/` z klasami) — prowadzący wyraźnie powiedział: jeden notebook
- **NIE generuj raportu PDF** — nie jest wymagany
- **NIE używaj 48 kHz** — 12 kHz wystarczy i ma wszystkie kombinacje
- **NIE rozbijaj Outer Race na pozycje** (godz. 3, 6, 12) — agregujemy w jedną klasę per rozmiar
- **NIE dodawaj testów jednostkowych** — niewymagane, marnują czas
- **NIE używaj transfer learning** z ImageNet — nieadekwatne dla sygnałów 1D
- **NIE używaj RNN/LSTM** w pierwszej iteracji — CNN 1D wystarczy, RNN to potencjalne rozszerzenie
- **NIE używaj per-window splitu** — data leakage
- **NIE pomijaj raportowania metryk per klasa** — confusion matrix + per-class F1 są kluczowe

---

## 9. Konwencje kodu

### Zmienne
- `RANDOM_STATE = 42` jako stała globalna
- `CLASSES = ['Normal', 'IR007', 'IR014', ...]` — lista 10 klas
- `SAMPLING_RATE = 12000` (Hz)
- `WINDOW_SIZE = 2048`
- `WINDOW_OVERLAP = 0.5`
- `BATCH_SIZE = 64`

### Naming
- Funkcje: `snake_case`
- Klasy: `PascalCase` (np. `BearingCNN`)
- Stałe: `UPPER_SNAKE`

### Komentarze
- **Po polsku** (zgodność z raportem)
- Każda funkcja ma jednoliniowy docstring po polsku
- Komentarze w kluczowych miejscach algorytmu

---

## 10. Bibliografia (do bibliografii w notebooku)

Minimum 5 pozycji:

1. **CWRU Bearing Data Center** — opis bazy danych
2. **Smith W.A., Randall R.B.** „Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study", Mechanical Systems and Signal Processing, 2015
3. **Zhang W. et al.** „A New Deep Learning Model for Fault Diagnosis with Good Anti-Noise and Domain Adaptation Ability on Raw Vibration Signals", Sensors, 2017
4. **PyTorch** — Paszke A. et al., NeurIPS 2019
5. **scikit-learn** — Pedregosa F. et al., JMLR 2011

---

## 11. Mapowanie do efektów kształcenia (z sylabusa)

Co Claude Code powinien mieć na uwadze projektując rozwiązanie:

- **EK1**: projektowanie systemu do gromadzenia/przetwarzania danych → pipeline okienkowania + splitu
- **EK2**: zaawansowana wiedza ML/AI → wybór architektury CNN, uzasadnienie hiperparametrów
- **EK3**: rozumienie możliwości metod → porównanie klasycznego ML vs CNN
- **EK5**: interpretowanie wyników → analiza confusion matrix per klasa, identyfikacja klas trudnych
- **EK6**: krytyczna ocena → uczciwe raportowanie ograniczeń (np. brak augmentacji, single seed)

---

## 12. Definicja sukcesu projektu

**Minimum sukcesu**:
- Notebook działa end-to-end (`Restart + Run All` zwraca 0 errors)
- 10 klas poprawnie sklasyfikowanych z accuracy > 85%
- Confusion matrix + 5 statystyk obecne dla każdej metody
- Wnioski merytorycznie odnoszą się do wyników

**Dobry sukces**:
- CNN > Random Forest w accuracy o ≥ 3 punkty procentowe
- Ablacja CNN+HP pokazuje mierzalną poprawę
- Per-class F1 ≥ 0.85 dla każdej z 10 klas

**Bardzo dobry sukces**:
- Accuracy testowa > 95% dla CNN
- Notebook jest czytelny i samodokumentujący się (markdown przed każdą sekcją kodu)
- Wnioski zawierają refleksję nad **trudnymi klasami** (np. Ball uszkodzenia są mniej charakterystyczne niż Inner/Outer Race — dlaczego?)

---

*Wersja: 1.0 · 2026-05-26 · Projekt 3 (CWRU) · Zespół Kobylas/Smoliński/Roszczenko*