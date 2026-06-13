# Projekt 1 — Rekonstrukcja tomogramów UST

Przedmiot: SIB 506 53 05. Zespół: 3 osoby.

Rekonstruujemy przekroje 64×64 pikseli z pomiarów czasu przelotu (ToF)
21-czujnikowej sondy ultradźwiękowej. Porównujemy cztery metody:
**CURI** i **Tikhonow** (baseline'y z Wykładu 2), **BWTR** (metoda główna z Wykładu 3)
oraz **MLP** (sieć gęsta, uczenie nadzorowane mapowania pomiar→obraz) jako
rozszerzenie porównawcze.

Kluczowe wyniki (test split, próbki z wtrąceniami): MLP IoU 0,973 — wykorzystuje
prior kształtu z danych (zwarte dyski), redukując problem do detekcji i lokalizacji;
metody klasyczne IoU ≈ 0,24–0,27 — rozwiązują pełny problem odwrotny bez założeń
o obrazie. Pakiet: **16 modułów**, **119 testów** pytest.

---

## Jak uruchomić

```bash
# Utwórz środowisko wirtualne i zainstaluj zależności
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[dev]"

# Uruchom testy
pytest tests/

# Otwórz notebook
jupyter notebook notebooks/eksperymenty.ipynb
```

> Dane (`data/*.csv`) oraz materiały referencyjne (`docs/`) są zawarte w repozytorium.

---

## Struktura projektu

```
.
├── data/               # Dane CSV (8 plików)
├── docs/               # PDFy materiałów referencyjnych
├── experiments/        # Wyniki eksperymentów JSON/CSV (lokalne)
├── notebooks/          # Notebook narracyjny
├── raport/             # Źródła raportu PDF
├── tests/              # Testy jednostkowe (pytest)
└── ust_toolbox/        # Pakiet biblioteczny (cała logika tutaj)
    ├── data/           # Wczytywanie danych (USTDataset)
    ├── physics/        # Geometria sondy, macierz wrażliwości S
    ├── preprocessing/  # Outliersy, m_NULL, delta
    ├── reconstructors/ # CURI, Tikhonow, BWTR, MLP + klasa bazowa
    ├── postprocessing/ # Segmentacja
    ├── evaluation/     # Metryki, benchmark
    └── visualization/  # Pomocnicze wykresy (wizualizacje w notebooku)
```

---

## Podział pracy

| Osoba | Zakres |
|-------|--------|
| **A** | Fizyka i dane: `ust_toolbox/physics/`, `ust_toolbox/data/`, `ust_toolbox/preprocessing/` |
| **B** | Baseline'y: `ust_toolbox/reconstructors/curi.py`, `tikhonov.py`, `ust_toolbox/evaluation/` |
| **C** | BWTR + raport: `ust_toolbox/reconstructors/bwtr.py`, ablacje, `raport/` |

Każdy pisze testy do swojego modułu w `tests/`.

---

## Ważne linki

- Reguły projektu: [CLAUDE.md](CLAUDE.md)
- Wykład 2 (CURI, Tikhonow): `docs/Wyklad_2_CURI.pdf`
- Wykład 3 (BWTR): `docs/Wyklad_3_BWTR.pdf`
- Klasa bazowa rekonstruktora: [ust_toolbox/reconstructors/base.py](ust_toolbox/reconstructors/base.py)
