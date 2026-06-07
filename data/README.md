# Dane — opis struktury

## Pliki

| Plik | Zawartość | Liczba próbek |
|------|-----------|---------------|
| `Data0im.csv` / `Data0meas.csv` | Pusty fantom (brak obiektów) | 361 |
| `Data1im.csv` / `Data1meas.csv` | 1 fantom | 77 |
| `Data2im.csv` / `Data2meas.csv` | 2 fantomy | 2835 |
| `Data3im.csv` / `Data3meas.csv` | 3 fantomy | 999 |

Łącznie: **4272 próbki**.

## Format plików

- **`Data{n}im.csv`** — obrazy (maski) fantomów. Kolumny sklejane: macierz 64×(64·K).
  Aby odzyskać próbkę k: `im[:, k*64:(k+1)*64]` → shape (64, 64).

- **`Data{n}meas.csv`** — pomiary ToF. Kolumny sklejane: macierz 21×(21·K).
  Aby odzyskać próbkę k: `meas[:, k*21:(k+1)*21]` → shape (21, 21).

## Pułapki

### Wartości masek
W Data2 i Data3 maski zawierają wartości `{0, 1, 2}` — wartość `2` oznacza
nakładanie się dwóch fantomów (47 + 24 pikseli w całym zbiorze, pomijalne).
**Zawsze binaryzuj:** `mask = (im > 0).astype(float)`.

### Asymetria macierzy pomiarowej
Macierz 21×21 **nie jest symetryczna** — asymetria ~2 ms wynika z różnic
elektroniki nadajnika i odbiornika. Decyzja per metoda: uśredniać `(M + M.T) / 2`
czy nie. Nie zakładaj symetrii z góry.

### Outliery
Obserwowane wartości ToF sięgają **32021 ms** (sprzętowe artefakty).
**Obowiązkowy pipeline preprocessingu przed rekonstrukcją:**
1. Symetryczna imputacja: jeśli `M[A,B] > 300`, zastąp przez `M[B,A]`
2. Fallback: jeśli po imputacji nadal `> 300`, clip do 300 ms
Stosowane identycznie dla wszystkich trzech metod.

### Referencja zerowa (m_NULL)
`m_NULL = mean(Data0meas)` — średnia po 361 próbkach pustego fantomu.
Obliczana raz i cache'owana. Różnica `Δm = M - m_NULL` to wektor wejściowy
do problemu odwrotnego.

## Stratyfikacja podziału train/test

Ze względu na silne niezbalansowanie klas (361/77/2835/999):
**NIE używaj losowego `train_test_split`**.
Stratyfikuj po grupie (`n_fantomów`), osobno dla każdego z Data0–Data3.
