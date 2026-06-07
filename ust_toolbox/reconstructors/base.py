"""
Moduł base — abstrakcyjna klasa bazowa dla wszystkich rekonstruktorów UST.
Definiuje kontrakt interfejsu: fit, predict, predict_batch, get_hyperparameters.
"""

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np

ReconstructionMode = Literal["raw", "segmented"]


class BaseReconstructor(ABC):
    """Abstrakcyjna klasa bazowa rekonstruktora tomograficznego UST.

    Każda metoda rekonstrukcji (CURI, Tikhonow, BWTR) musi dziedziczyć
    po tej klasie i implementować wszystkie cztery metody abstrakcyjne.

    Konwencja kształtów (shape) w API publicznym:
      - pomiary M: (K, 21, 21) — K próbek, macierz 21×21 czasów ToF [ms]
      - obrazy I:  (K, 64, 64) — K próbek, maska/tomogram 64×64 pikseli
    Spłaszczanie do wektorów odbywa się wyłącznie wewnątrz implementacji metod.
    """

    @abstractmethod
    def fit(self, M: np.ndarray, I: np.ndarray) -> None:
        """Kalibruje rekonstruktor na zbiorze treningowym.

        Parametry
        ---------
        M : np.ndarray, shape (K, 21, 21)
            Macierze pomiarowe (czasy ToF) po preprocessingu — bez outlierów,
            z odjętym m_NULL (Δm) lub surowe, zależnie od metody.
        I : np.ndarray, shape (K, 64, 64)
            Referencyjne obrazy (maski fantomów) zbinaryzowane do {0, 1}.
        """

    @abstractmethod
    def predict(self, M: np.ndarray, mode: ReconstructionMode = "raw") -> np.ndarray:
        """Rekonstruuje jeden tomogram.

        Parametry
        ---------
        M : np.ndarray, shape (21, 21)
            Jedna macierz pomiarowa po preprocessingu.
        mode : 'raw' | 'segmented'
            'raw'       → ciągłe wartości [0, 1] (do SSIM, MSE).
            'segmented' → binarna maska {0, 1} po postprocessingu (do IoU, Dice, phantom_error).

        Zwraca
        ------
        np.ndarray, shape (64, 64).
        """

    @abstractmethod
    def predict_batch(
        self, M_batch: np.ndarray, mode: ReconstructionMode = "raw"
    ) -> np.ndarray:
        """Rekonstruuje batch tomogramów (zob. `predict`)."""

    @abstractmethod
    def get_hyperparameters(self) -> dict:
        """Zwraca słownik aktualnych hiperparametrów rekonstruktora.

        Zwraca
        ------
        dict
            Klucze zależą od metody, np. {"lambda": 1e-3} dla Tikhonowa
            lub {"block_size": 8, "n_dct_coeffs": 3} dla BWTR.
            Używany przez pętlę benchmarkową i logging do experiments/.
        """
