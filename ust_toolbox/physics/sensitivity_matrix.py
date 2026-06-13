"""Macierz wrażliwości S ∈ ℝ^{N_par×4096} dla forward modelu UST."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from ust_toolbox.physics.geometry import ProbeGeometry


def rasterize_line(
    p1: tuple[float, float],
    p2: tuple[float, float],
    grid_size: int = 64,
    width: float = 1.0,
    smoothing_sigma: float = 0.0,
) -> np.ndarray:
    """
    Rasteryzuje linię między p1 i p2 na siatce grid_size × grid_size.

    Implementacja: dla każdego piksela obliczamy odległość prostopadłą od odcinka
    (p1→p2). Piksele w odległości ≤ width otrzymują wagę liniowo malejącą do 0
    w odległości width (kształt trójkątny). Wagi są normalizowane przez długość
    odcinka — tak by suma po pikselach była proporcjonalna do długości promienia
    (model liniowy ToF). Opcjonalne rozmycie Gaussa modeluje skończoną
    aperturę aparatu w UST.

    Args:
        p1, p2: punkty końcowe (row, col), współrzędne ciągłe.
        grid_size: rozmiar siatki.
        width: promień wrażliwości w pikselach (linia szersza niż 1 px).
        smoothing_sigma: jeśli >0, dodatkowy filtr Gaussa po rasteryzacji.

    Returns:
        Maska 2D (grid_size, grid_size).
    """
    y, x = np.mgrid[0:grid_size, 0:grid_size].astype(np.float64)
    r1, c1 = p1
    r2, c2 = p2
    dr, dc = r2 - r1, c2 - c1
    L2 = dr * dr + dc * dc
    if L2 < 1e-12:
        return np.zeros((grid_size, grid_size), dtype=np.float64)
    L = np.sqrt(L2)

    # Parametr t wzdłuż odcinka (0..1) — projekcja każdego piksela.
    t = ((y - r1) * dr + (x - c1) * dc) / L2
    t_clamped = np.clip(t, 0.0, 1.0)
    proj_y = r1 + t_clamped * dr
    proj_x = c1 + t_clamped * dc
    dist = np.sqrt((y - proj_y) ** 2 + (x - proj_x) ** 2)

    # Wagi trójkątne: 1 w środku linii, 0 na zewnątrz `width`.
    # Tylko piksele rzutowane na odcinek (0<t<1) — końcówki obcięte.
    weight = np.clip(1.0 - dist / max(width, 1e-6), 0.0, 1.0)
    inside_segment = (t >= 0.0) & (t <= 1.0)
    weight = weight * inside_segment

    if smoothing_sigma > 0.0:
        weight = gaussian_filter(weight, sigma=smoothing_sigma)

    return weight


def build_sensitivity_matrix(
    geometry: ProbeGeometry,
    width: float = 1.0,
    smoothing_sigma: float = 0.0,
    symmetric: bool = True,
    endpoint_boost: float = 0.0,
) -> np.ndarray:
    """
    Buduje macierz wrażliwości S dla wszystkich par czujników.

    Args:
        geometry: pozycje czujników (21 na okręgu).
        width: szerokość promienia wrażliwości w pikselach.
        smoothing_sigma: rozmycie Gaussa promieni (0 = brak).
        symmetric: True → 210 par (i<j), False → 420 par (i≠j).
        endpoint_boost: dodatkowa wrażliwość przy końcach promieni
            (0 = brak, obserwacja z Wykładu 2).

    Returns:
        S: shape (N_par, grid_size**2). Wiersze odpowiadają parom w kolejności
        zwracanej przez geometry.sensor_pairs(symmetric).
    """
    positions = geometry.sensor_positions
    pairs = geometry.sensor_pairs(symmetric=symmetric)
    g = geometry.grid_size
    S = np.zeros((len(pairs), g * g), dtype=np.float64)

    for k, (i, j) in enumerate(pairs):
        m = rasterize_line(
            tuple(positions[i]), tuple(positions[j]),
            grid_size=g, width=width, smoothing_sigma=smoothing_sigma,
        )
        if endpoint_boost > 0.0:
            # Gaussowskie "kropki" w końcówkach promieni — wzmocnienie czułości.
            yy, xx = np.mgrid[0:g, 0:g].astype(np.float64)
            for pi in (positions[i], positions[j]):
                d2 = (yy - pi[0]) ** 2 + (xx - pi[1]) ** 2
                m = m + endpoint_boost * np.exp(-d2 / 2.0)
        S[k] = m.ravel()

    return S


def _pair_index_matrix(symmetric: bool) -> tuple[np.ndarray, np.ndarray]:
    """Zwraca (i, j) — indeksy par w tej samej kolejności co sensor_pairs."""
    if symmetric:
        return np.triu_indices(21, k=1)
    mask = ~np.eye(21, dtype=bool)
    i, j = np.where(mask)
    return i, j


def forward_predict(
    S: np.ndarray,
    masks: np.ndarray,
    m_null: np.ndarray | None = None,
    symmetric: bool = True,
) -> np.ndarray:
    """
    Forward: M_pred = unflatten(S @ I_m) [+ m_NULL].

    Args:
        S: shape (N_par, 4096).
        masks: (K, 64, 64) lub (64, 64).
        m_null: opcjonalny offset (21, 21).
        symmetric: jak interpretować pary (jak w build_sensitivity_matrix).

    Returns:
        Predykcje (K, 21, 21) lub (21, 21).
    """
    single = masks.ndim == 2
    if single:
        masks = masks[None, ...]

    K = masks.shape[0]
    X = masks.reshape(K, -1)  # (K, 4096)
    delta_flat = X @ S.T      # (K, N_par)

    i_idx, j_idx = _pair_index_matrix(symmetric)
    out = np.zeros((K, 21, 21), dtype=np.float64)
    out[:, i_idx, j_idx] = delta_flat
    if symmetric:
        out = out + out.transpose(0, 2, 1)  # symetryzacja
    if m_null is not None:
        out = out + m_null

    return out[0] if single else out


# Domyślna ścieżka konfiguracji S — liczona względem położenia pakietu,
# nie względem katalogu uruchomienia (CWD). Plik leży w
# ust_toolbox/physics/, więc parents[2] = katalog główny projektu.
_DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "experiments" / "chosen_S_config.json"


def load_chosen_S(
    config_path: Path | str = _DEFAULT_CONFIG,
) -> tuple[np.ndarray, ProbeGeometry]:
    """
    Wczytuje finalną konfigurację S z pliku JSON i buduje macierz wrażliwości.

    Używane przez wszystkie rekonstruktory — gwarantuje spójność macierzy S
    między metodami (jeden plik konfiguracyjny, jedno źródło prawdy).

    Returns:
        S: macierz wrażliwości (210, 4096) lub (420, 4096) zależnie od symmetric.
        geometry: obiekt ProbeGeometry użyty do budowy S.
    """
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    g = cfg["geometry"]
    s = cfg["sensitivity"]
    geometry = ProbeGeometry(
        n_sensors=g.get("n_sensors", 21),
        grid_size=g.get("grid_size", 64),
        center=tuple(g["center"]),
        radius=g["radius"],
        angle_offset=g["angle_offset_rad"],
        direction=g["direction"],
    )
    S = build_sensitivity_matrix(
        geometry,
        width=s["width"],
        smoothing_sigma=s["smoothing_sigma"],
        symmetric=s.get("symmetric", True),
        endpoint_boost=s.get("endpoint_boost", 0.0),
    )
    return S, geometry


def validate_forward_model(
    S: np.ndarray,
    masks: np.ndarray,
    measurements: np.ndarray,
    m_null: np.ndarray,
    symmetric: bool = True,
) -> dict:
    """
    Walidacja: korelacja S·I_m vs Δm (obserwowane), per próbka i średnio.

    Returns:
        dict z 'correlation', 'correlation_per_sample', 'scale_factor',
        'rmse_normalized'.
    """
    K = masks.shape[0]
    X = masks.reshape(K, -1)
    pred_delta = X @ S.T  # (K, N_par)

    # Obserwowane Δm spłaszczone do tych samych par.
    i_idx, j_idx = _pair_index_matrix(symmetric)
    delta_obs_full = measurements - m_null
    obs_delta = delta_obs_full[:, i_idx, j_idx]  # (K, N_par)

    # Korelacja Pearsona per próbka.
    corrs = np.zeros(K, dtype=np.float64)
    for k in range(K):
        a, b = pred_delta[k], obs_delta[k]
        if a.std() < 1e-12 or b.std() < 1e-12:
            corrs[k] = 0.0
        else:
            corrs[k] = np.corrcoef(a, b)[0, 1]

    # Globalny współczynnik skali (najmniejsze kwadraty).
    a_flat = pred_delta.ravel()
    b_flat = obs_delta.ravel()
    denom = float((a_flat * a_flat).sum())
    scale = float((a_flat * b_flat).sum() / denom) if denom > 1e-12 else 0.0
    residual = b_flat - scale * a_flat
    rmse_norm = float(np.sqrt((residual ** 2).mean()) / (b_flat.std() + 1e-12))

    return {
        "correlation": float(corrs.mean()),
        "correlation_per_sample": corrs,
        "scale_factor": scale,
        "rmse_normalized": rmse_norm,
    }
