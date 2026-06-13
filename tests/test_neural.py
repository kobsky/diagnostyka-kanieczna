"""Testy rekonstruktorów sieciowych (neural.py) — normalizacja, kontrakt, trening."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from ust_toolbox.reconstructors.base import BaseReconstructor
from ust_toolbox.reconstructors.neural import (
    N_FEATURES,
    N_PIXELS,
    MeasurementNormalizer,
    MLPReconstructor,
    _MLPNet,
    count_parameters,
)


# --------------------------------------------------------------------- #
# Dane syntetyczne: pomiary ~100 ms + sygnał zależny od maski.           #
# --------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def synthetic_data() -> dict:
    rng = np.random.default_rng(42)
    m_null = np.full((21, 21), 100.0)

    def make_split(k: int) -> tuple[np.ndarray, np.ndarray]:
        masks = np.zeros((k, 64, 64))
        for i in range(k):
            r, c = rng.integers(8, 56, size=2)
            masks[i, r - 3 : r + 3, c - 3 : c + 3] = 1.0
        # Sygnał pomiarowy skorelowany z polem maski + szum.
        signal = masks.sum(axis=(1, 2), keepdims=True) / 36.0
        M = m_null + signal * rng.normal(1.0, 0.1, size=(k, 21, 21))
        return M, masks

    M_train, I_train = make_split(48)
    M_val, I_val = make_split(16)
    return {
        "m_null": m_null,
        "M_train": M_train, "I_train": I_train,
        "M_val": M_val, "I_val": I_val,
    }


@pytest.fixture(scope="module")
def fitted_mlp(synthetic_data: dict) -> MLPReconstructor:
    """Mały MLP wytrenowany krótko na danych syntetycznych (współdzielony)."""
    rec = MLPReconstructor(
        hidden=(64, 64),
        batch_size=16,
        max_epochs=5,
        patience=20,
        m_null=synthetic_data["m_null"],
    )
    rec.fit(
        synthetic_data["M_train"], synthetic_data["I_train"],
        synthetic_data["M_val"], synthetic_data["I_val"],
    )
    return rec


# --------------------------------------------------------------------- #
# MeasurementNormalizer                                                  #
# --------------------------------------------------------------------- #

class TestMeasurementNormalizer:
    def test_train_po_transformacji_ma_mu_0_sigma_1(self) -> None:
        rng = np.random.default_rng(0)
        X = rng.normal(5.0, 3.0, size=(100, N_FEATURES))
        Xt = MeasurementNormalizer().fit_transform(X)
        assert np.allclose(Xt.mean(axis=0), 0.0, atol=1e-10)
        assert np.allclose(Xt.std(axis=0), 1.0, atol=1e-10)

    def test_transform_uzywa_parametrow_z_fit(self) -> None:
        rng = np.random.default_rng(1)
        X_train = rng.normal(0.0, 1.0, size=(50, 4))
        X_other = rng.normal(10.0, 5.0, size=(20, 4))
        norm = MeasurementNormalizer().fit(X_train)
        Xt = norm.transform(X_other)
        # Inny rozkład → po transformacji parametrami train NIE jest z-score.
        assert not np.allclose(Xt.mean(axis=0), 0.0, atol=0.5)

    def test_stala_cecha_nie_powoduje_dzielenia_przez_zero(self) -> None:
        X = np.ones((10, 3))
        Xt = MeasurementNormalizer().fit_transform(X)
        assert np.all(np.isfinite(Xt))

    def test_transform_bez_fit_rzuca(self) -> None:
        with pytest.raises(RuntimeError):
            MeasurementNormalizer().transform(np.ones((5, 3)))


# --------------------------------------------------------------------- #
# Architektura MLP                                                       #
# --------------------------------------------------------------------- #

class TestMLPNet:
    def test_forward_pass_zwraca_poprawny_ksztalt(self) -> None:
        net = _MLPNet()
        net.eval()
        out = net(torch.randn(8, N_FEATURES))
        assert out.shape == (8, N_PIXELS)

    def test_liczba_parametrow_w_oczekiwanym_zakresie(self) -> None:
        # 210→512→1024→2048→1024→4096 + BatchNorm ≈ 9.0M parametrów.
        n = count_parameters(_MLPNet())
        assert 8_000_000 < n < 10_000_000

    def test_bias_ostatniej_warstwy_zainicjalizowany(self) -> None:
        net = _MLPNet(final_bias_init=-4.0)
        assert torch.allclose(net.head.bias, torch.full((N_PIXELS,), -4.0))


# --------------------------------------------------------------------- #
# Kontrakt BaseReconstructor + trening                                   #
# --------------------------------------------------------------------- #

class TestMLPReconstructor:
    def test_dziedziczy_kontrakt(self) -> None:
        assert issubclass(MLPReconstructor, BaseReconstructor)
        rec = MLPReconstructor()
        for method in ("fit", "predict", "predict_batch", "get_hyperparameters"):
            assert callable(getattr(rec, method))

    def test_predict_przed_fit_rzuca(self) -> None:
        rec = MLPReconstructor(m_null=np.zeros((21, 21)))
        with pytest.raises(RuntimeError):
            rec.predict(np.zeros((21, 21)))

    def test_krotki_trening_zbiega(self, fitted_mlp: MLPReconstructor) -> None:
        hist = fitted_mlp.history_
        assert hist is not None
        assert hist["train_loss"][-1] < hist["train_loss"][0]

    def test_predict_raw_w_zakresie_0_1(
        self, fitted_mlp: MLPReconstructor, synthetic_data: dict
    ) -> None:
        out = fitted_mlp.predict(synthetic_data["M_val"][0], mode="raw")
        assert out.shape == (64, 64)
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_predict_segmented_binarny(
        self, fitted_mlp: MLPReconstructor, synthetic_data: dict
    ) -> None:
        out = fitted_mlp.predict_batch(synthetic_data["M_val"], mode="segmented")
        assert out.shape == (16, 64, 64)
        assert set(np.unique(out)).issubset({0, 1})

    def test_pos_weight_policzony_z_train(
        self, fitted_mlp: MLPReconstructor, synthetic_data: dict
    ) -> None:
        y = synthetic_data["I_train"]
        expected = (y.size - y.sum()) / y.sum()
        assert fitted_mlp.pos_weight == pytest.approx(expected)

    def test_get_hyperparameters_zwraca_komplet(
        self, fitted_mlp: MLPReconstructor
    ) -> None:
        hp = fitted_mlp.get_hyperparameters()
        for key in ("architecture", "lr", "pos_weight", "threshold", "n_parameters"):
            assert key in hp

    def test_save_load_zachowuje_predykcje(
        self, fitted_mlp: MLPReconstructor, synthetic_data: dict, tmp_path
    ) -> None:
        path = tmp_path / "mlp.pt"
        fitted_mlp.save(path)
        loaded = MLPReconstructor.load(path)
        orig = fitted_mlp.predict_batch(synthetic_data["M_val"], mode="raw")
        restored = loaded.predict_batch(synthetic_data["M_val"], mode="raw")
        np.testing.assert_allclose(orig, restored, rtol=1e-6)
