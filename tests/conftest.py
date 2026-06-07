"""Wspólne fixtury pytest dla testów ust_toolbox."""
from __future__ import annotations

import numpy as np
import pytest

from ust_toolbox.reconstructors.base import BaseReconstructor


class DummyReconstructor(BaseReconstructor):
    """
    Rekonstruktor referencyjny zwracający rzadką losową maskę.

    Używany w testach benchmarku oraz jako sanity-check (każda prawdziwa metoda
    powinna pobić DummyReconstructor pod IoU/Dice).
    """

    def __init__(self, seed: int = 0, density: float = 0.05) -> None:
        self.seed = seed
        self.density = density
        self._rng = np.random.default_rng(seed)

    def fit(self, M: np.ndarray, I: np.ndarray) -> None:  # noqa: N803
        return None  # nic do nauczenia

    def predict(self, M: np.ndarray, mode: str = "raw") -> np.ndarray:
        out = (self._rng.random((64, 64)) < self.density).astype(np.float64)
        return out.astype(np.uint8) if mode == "segmented" else out

    def predict_batch(self, M_batch: np.ndarray, mode: str = "raw") -> np.ndarray:  # noqa: N803
        rng = np.random.default_rng(self.seed)
        out = (rng.random((M_batch.shape[0], 64, 64)) < self.density).astype(
            np.float64
        )
        return out.astype(np.uint8) if mode == "segmented" else out

    def get_hyperparameters(self) -> dict:
        return {"seed": self.seed, "density": self.density}


@pytest.fixture
def dummy_reconstructor() -> DummyReconstructor:
    return DummyReconstructor(seed=0, density=0.05)
