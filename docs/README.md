# Wykłady — mapa zawartości

## Pliki

| Plik | Temat | Metody |
|------|-------|--------|
| `Wyklad_1_Wprowadzenie.pdf` | Wprowadzenie do przedmiotu, sonda UST, model ToF | — |
| `Wyklad_2_CURI.pdf` | Metoda CURI, regularyzacja Tikhonowa, dobór λ | CURI, Tikhonow |
| `Wyklad_3_BWTR.pdf` | Metoda BWTR, reprezentacja DCT bloków | BWTR |
| `Wyklad_4_Wibroakustyka.pdf` | Diagnostyka wibroakustyczna ML (Projekt 3) | — |

> Wykłady 1 i 4 mają charakter kontekstowy — kluczowe dla implementacji są 2 i 3.

---

## Notacja prowadzącego (Wykłady 2–3)

| Symbol | Znaczenie | W kodzie |
|--------|-----------|----------|
| `S` | Macierz wrażliwości ℝ^{210×4096} | `sensitivity_matrix.py` |
| `m` | Wektor pomiarów (spłaszczona macierz 21×21) | `M.flatten()` wewnątrz metod |
| `m_NULL` | Referencja — pomiar bez fantomu | `null_measurement.py` |
| `Δm` / `b` | Różnica `m - m_NULL` (wektor wejściowy do problemu odwrotnego) | `delta.py` |
| `I` | Obraz (tomogram) 64×64 spłaszczony do wektora 4096 | `I.flatten()` wewnątrz metod |
| `λ` | Parametr regularyzacji Tikhonowa | `tikhonov.py` |
| `C(λ)` | Współczynnik uwarunkowania `(λ_max + λ) / (λ_min + λ)` | dobór λ |
| `J_DCT` | Baza DCT dla bloków w BWTR | `bwtr.py` |

---

## Kluczowe wzory

### Problem prosty (forward model)
```
m = S · I_vec + m_NULL
```
Kryterium walidacji: `corr(S · I_m + m_NULL, M_real) > 0.9` na Data1.

### CURI — projekcja wsteczna
```
I_vec = S^T · Δm
```

### Tikhonow — regularyzacja
```
I_vec = (S^T S + λI)^{-1} S^T · Δm
```
Dobór λ: wybierz tak, by `C(λ) ≈ C_target` (nie L-curve, nie cross-validation).

### BWTR — reprezentacja DCT bloków
Obraz podzielony na bloki N×N; każdy blok reprezentowany przez K
współczynników DCT. Domyślnie: N=8, K=3 → 192 niewiadome < 210 pomiarów.
