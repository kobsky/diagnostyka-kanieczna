"""Geometria 21-czujnikowej sondy UST: pozycje na okręgu, kalibracja, wizualizacja."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class ProbeGeometry:
    """
    Geometria sondy UST: 21 czujników rozmieszczonych równomiernie na okręgu.

    Numeracja czujników w danych może odbiegać od porządku fizycznego wokół
    okręgu (multiplekser, kolejność wiązki kablowej, konwencja producenta).
    Parametry `angle_offset` i `direction` służą do kalibracji.

    Konwencja kątów:
    - Środek: (cy, cx) w siatce 64×64.
    - Kąt 0 = wschód (col rośnie, row = cy).
    - Kąt rośnie przeciwnie do ruchu wskazówek zegara w układzie matematycznym,
      ale ponieważ w obrazie row rośnie w dół, używamy `rows = cy - r·sin(α)`.
    - direction="CCW": kolejne czujniki mają rosnący kąt.
    - direction="CW":  kolejne czujniki mają malejący kąt.

    Jeśli mamy referencyjny m_NULL, zalecane jest `from_calibration(m_null)`
    zamiast ręcznego dobierania `angle_offset` / `direction`.
    """

    n_sensors: int = 21
    grid_size: int = 64
    center: tuple[float, float] = (31.5, 31.5)
    radius: float = 31.0
    angle_offset: float = 0.0
    direction: Literal["CW", "CCW"] = "CCW"

    @property
    def sensor_positions(self) -> np.ndarray:
        """
        Pozycje 21 czujników w siatce z uwzględnieniem angle_offset i direction.

        Returns:
            array shape (21, 2): kolumny [row, col].
            Indeks i odpowiada NUMEROWI czujnika W DANYCH (nie pozycji
            fizycznej na okręgu).
        """
        sign = 1.0 if self.direction == "CCW" else -1.0
        angles = (
            self.angle_offset
            + sign * 2.0 * np.pi * np.arange(self.n_sensors) / self.n_sensors
        )
        cy, cx = self.center
        cols = cx + self.radius * np.cos(angles)
        rows = cy - self.radius * np.sin(angles)
        return np.column_stack([rows, cols])

    def sensor_pairs(self, symmetric: bool = True) -> list[tuple[int, int]]:
        """Lista par: symmetric=True → 210 par (i<j); False → 420 (i≠j)."""
        n = self.n_sensors
        if symmetric:
            return [(i, j) for i in range(n) for j in range(i + 1, n)]
        return [(i, j) for i in range(n) for j in range(n) if i != j]

    def visualize(
        self,
        ax: matplotlib.axes.Axes | None = None,
        show_indices: bool = True,
        title: str | None = None,
    ) -> matplotlib.axes.Axes:
        """Rysuje siatkę 64×64 z pozycjami czujników i ich indeksami."""
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))
        ax.set_xlim(-1, self.grid_size)
        ax.set_ylim(self.grid_size, -1)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.add_patch(plt.Rectangle((0, 0), self.grid_size, self.grid_size,
                                    fill=False, edgecolor="black"))
        pos = self.sensor_positions
        ax.scatter(pos[:, 1], pos[:, 0], c="red", s=60, zorder=3)
        if show_indices:
            for i, (r, c) in enumerate(pos):
                ax.annotate(str(i), (c, r), textcoords="offset points",
                            xytext=(6, -2), fontsize=8, color="darkred")
        if title is None:
            title = (
                f"Geometria sondy: {self.n_sensors} czujników, "
                f"offset={np.degrees(self.angle_offset):.1f}°, "
                f"dir={self.direction}"
            )
        ax.set_title(title)
        ax.set_xlabel("kolumna")
        ax.set_ylabel("wiersz")
        return ax

    @classmethod
    def from_calibration(
        cls,
        m_null: np.ndarray,
        grid_size: int = 64,
        center: tuple[float, float] = (31.5, 31.5),
        radius: float | None = None,
        random_state: int = 42,
        n_offset_grid: int = 360,
    ) -> "ProbeGeometry":
        """
        Auto-kalibracja geometrii z referencyjnego pomiaru pustej sondy (m_NULL).

        Procedura:
        1. Symetryzacja m_null = (m_null + m_null.T)/2, diag = 0.
        2. MDS 2D z dissimilarity='precomputed' → punkty `mds_xy ∈ R^{21×2}`.
        3. Centrowanie punktów do (0,0).
        4. Grid search po (direction ∈ {CCW, CW}) × (angle_offset z gridu
           o `n_offset_grid` wartościach w [0, 2π)) — dla każdej kombinacji
           liczymy `sensor_positions`, centrujemy, normujemy skalę do
           rozmiaru MDS, mierzymy sumę kwadratów odległości do `mds_xy`
           (po rotacji punktów MDS znormalizowanych). Wybieramy najlepszą.

        Args:
            m_null: shape (21, 21).
            grid_size, center, radius: geometria siatki tomogramu.
            random_state: seed MDS.
            n_offset_grid: rozdzielczość gridu kątowego dla offsetu.

        Returns:
            ProbeGeometry z dopasowanymi `angle_offset` i `direction`.

        Notes:
            Promień nie wpływa na korelację forward modelu (skala wchodzi
            przez `scale_factor` w validate_forward_model). Domyślnie 31.0.
        """
        from sklearn.manifold import MDS

        if m_null.shape != (21, 21):
            raise ValueError(f"Oczekiwano (21,21), otrzymano {m_null.shape}")

        D = (m_null + m_null.T) / 2.0
        np.fill_diagonal(D, 0.0)
        D = np.clip(D, 0.0, None)  # MDS wymaga nieujemnych odległości

        mds = MDS(
            n_components=2,
            metric="precomputed",  # zastępuje przestarzały argument 'dissimilarity'
            init="random",         # jawnie: losowa inicjalizacja (dotychczasowe zachowanie)
            random_state=random_state,
            n_init=10,
            normalized_stress="auto",
        )
        mds_xy = mds.fit_transform(D)
        mds_xy = mds_xy - mds_xy.mean(axis=0)
        # Normalizacja: średni promień MDS = 1.
        mds_r = np.linalg.norm(mds_xy, axis=1).mean()
        if mds_r < 1e-12:
            raise RuntimeError("MDS zwróciło zdegenerowane punkty.")
        mds_unit = mds_xy / mds_r

        if radius is None:
            radius = 31.0

        # Algorytm kalibracji:
        # 1. MDS daje 21 punktów w 2D, ułożonych na okręgu, ale numeracja danych
        #    może być permutowana wokół okręgu (multiplekser).
        # 2. Wyznaczamy kąt każdego punktu w MDS — to są kąty SUROWE, w układzie
        #    MDS, który jest agnostyczny względem rotacji i odbicia osi.
        # 3. Aby zmapować do naszej konwencji (row=cy-r·sinα, col=cx+r·cosα),
        #    próbujemy 4 wzajemnie wykluczające się przypisania osi MDS
        #    do (row_off, col_off): (a,b)→(a,b), (a,b)→(b,a), (a,b)→(-a,b),
        #    (a,b)→(a,-b). Po każdej transformacji liczymy α_i = arctan2(-r,c)
        #    i sprawdzamy, czy α_i tworzą *regularny* ciąg z krokiem ±2π/21
        #    (kierunek = direction).
        # 4. Przypadek z najwyższą regularnością wygrywa: stąd direction
        #    i angle_offset.

        # Pełna grupa 8 izometrii 2D (swap osi × znak każdej osi).
        u, v = mds_unit[:, 0], mds_unit[:, 1]
        candidates_axes = [
            (u, v), (-u, v), (u, -v), (-u, -v),
            (v, u), (-v, u), (v, -u), (-v, -u),
        ]

        best = None
        step = 2.0 * np.pi / 21.0
        idx = np.arange(21)
        for axes_idx, (row_axis, col_axis) in enumerate(candidates_axes):
            # Kąty w natywnej konwencji.
            alpha = np.arctan2(-row_axis, col_axis)
            alpha0 = alpha[0]
            # Dla obu kierunków sprawdzamy spójność: czy alpha[i] ≈ alpha0 ± i·step.
            for cw in (False, True):
                sign = -1.0 if cw else 1.0
                predicted = alpha0 + sign * step * idx
                # Residual modulo 2π (wrap do [-π, π]):
                diff = np.angle(np.exp(1j * (alpha - predicted)))
                # Suma kwadratów residuów = miara regularności (im mniej, tym lepiej).
                err = float((diff ** 2).sum())
                if best is None or err < best["err"]:
                    best = {
                        "err": err,
                        "axes_idx": axes_idx,
                        "cw": cw,
                        "angle_offset": float(alpha0),
                    }

        return cls(
            grid_size=grid_size,
            center=center,
            radius=radius,
            angle_offset=best["angle_offset"],
            direction=("CW" if best["cw"] else "CCW"),
        )
