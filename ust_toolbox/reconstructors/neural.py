"""
Rekonstruktory sieciowe — uczenie nadzorowane problemu odwrotnego UST.

Zamiast jawnego modelu fizycznego (macierz wrażliwości S) sieć uczy się
mapowania pomiary → obraz bezpośrednio z par (Δm, maska). Wejściem jest
wektor 210 cech (górny trójkąt Δm = preprocess(M) − m_NULL — ten sam
pipeline preprocessingu co CURI/Tikhonow/BWTR), wyjściem 4096 logitów
pikseli obrazu 64×64.

Moduł zawiera:
  - `MeasurementNormalizer` — standaryzacja z-score cech wejściowych;
    parametry (μ, σ) liczone WYŁĄCZNIE na zbiorze treningowym i aplikowane
    do val/test (normalizacja z całości danych byłaby wyciekiem informacji).
  - `MLPReconstructor` — wielowarstwowy perceptron rozwiązujący problem
    odwrotny przez uczenie nadzorowane (pełnoprawna metoda sieciowa,
    porównywana z CURI/Tikhonow/BWTR).

Kluczowe decyzje konstrukcyjne:
  - Strata `BCEWithLogitsLoss(pos_weight=...)`: wtrącenia zajmują ~2%
    pikseli, bez ważenia klasy pozytywnej sieć minimalizuje stratę
    przewidując samo tło. `pos_weight` = stosunek liczby pikseli tła do
    pikseli wtrąceń, policzony z train.
  - Bias ostatniej warstwy inicjalizowany na −4.0: sigmoid(−4) ≈ 0.018,
    czyli a priori sieć przewiduje gęstość wtrąceń ~2% zamiast 50%.
    Bez tego pierwsze epoki marnują się na sprowadzanie wyjścia do
    właściwej skali rzadkości.
  - Early stopping na stracie walidacyjnej liczonej TYLKO na próbkach
    z wtrąceniami: puste próbki (Data0) są trywialne i dominując średnią
    maskowałyby moment, w którym sieć przestaje się poprawiać na próbkach
    informatywnych.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ust_toolbox.evaluation.metrics import iou_per_sample
from ust_toolbox.preprocessing.delta import flatten_measurement
from ust_toolbox.preprocessing.null_measurement import estimate_null_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements
from ust_toolbox.reconstructors.base import BaseReconstructor, ReconstructionMode

RANDOM_STATE: int = 42
N_FEATURES: int = 210  # górny trójkąt macierzy 21×21 bez diagonali
N_PIXELS: int = 64 * 64


class MeasurementNormalizer:
    """Standaryzacja z-score wektora cech pomiarowych (per cecha).

    Parametry (μ, σ) wyznaczane wyłącznie na zbiorze treningowym (`fit`),
    następnie aplikowane do dowolnego zbioru (`transform`). Cechy o zerowej
    wariancji dostają σ=1, żeby uniknąć dzielenia przez zero.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "MeasurementNormalizer":  # noqa: N803
        """Wyznacza μ i σ per cecha na zbiorze treningowym (K, n_cech)."""
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std < 1e-12, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Standaryzuje cechy parametrami z `fit`."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Normalizer nie jest dopasowany — wywołaj fit().")
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        return self.fit(X).transform(X)


class _MLPNet(nn.Module):
    """Płaski MLP: 210 → warstwy ukryte → 4096 logitów pikseli."""

    def __init__(
        self,
        in_features: int = N_FEATURES,
        hidden: tuple[int, ...] = (512, 1024, 2048, 1024),
        out_features: int = N_PIXELS,
        dropout: float = 0.3,
        final_bias_init: float = -4.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev, out_features)
        # sigmoid(−4) ≈ 0.018 ≈ a priori gęstość wtrąceń — patrz docstring modułu.
        nn.init.constant_(self.head.bias, final_bias_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def count_parameters(model: nn.Module) -> int:
    """Liczba trenowalnych parametrów modelu."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MLPReconstructor(BaseReconstructor):
    """Metoda sieciowa: wielowarstwowy perceptron rozwiązujący problem odwrotny.

    Uczy się odwzorowania pomiar→obraz bezpośrednio z par (Δm, maska), bez
    jawnego modelu fizycznego. Wpina się w tę samą pętlę porównawczą i te same
    metryki co metody klasyczne przez kontrakt `BaseReconstructor`.

    Pipeline `fit`:
        1. preprocess (imputacja symetryczna + clip 300) — jak metody klasyczne,
        2. m_NULL z próbek Data0 zbioru treningowego (o ile nie podany jawnie),
        3. Δm = M − m_NULL → `flatten_measurement` → 210 cech,
        4. z-score (μ, σ z train) → trening z early stoppingiem,
        5. dobór progu segmentacji na walidacji (maksymalizacja IoU
           na próbkach z wtrąceniami).
    """

    def __init__(
        self,
        hidden: tuple[int, ...] = (512, 1024, 2048, 1024),
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 64,
        max_epochs: int = 150,
        patience: int = 20,
        lr_step: int = 25,
        lr_gamma: float = 0.5,
        pos_weight: float | None = None,
        threshold: float = 0.5,
        final_bias_init: float = -4.0,
        m_null: np.ndarray | None = None,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.hidden = tuple(hidden)
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.lr_step = lr_step
        self.lr_gamma = lr_gamma
        self.pos_weight = pos_weight
        self.threshold = threshold
        self.final_bias_init = final_bias_init
        self.m_null = m_null
        self.random_state = random_state

        self.normalizer = MeasurementNormalizer()
        self.model: nn.Module | None = None
        self.history_: dict | None = None
        self._device = torch.device("cpu")

    # ------------------------------------------------------------------ #
    # Budowa sieci — nadpisywane w klasach pochodnych.                    #
    # ------------------------------------------------------------------ #

    def _build_model(self) -> nn.Module:
        return _MLPNet(
            in_features=N_FEATURES,
            hidden=self.hidden,
            out_features=N_PIXELS,
            dropout=self.dropout,
            final_bias_init=self.final_bias_init,
        )

    # ------------------------------------------------------------------ #
    # Pipeline danych                                                     #
    # ------------------------------------------------------------------ #

    def _features(self, M: np.ndarray, fit_normalizer: bool = False) -> np.ndarray:  # noqa: N803
        """preprocess → Δm → flatten → z-score. Zwraca (K, 210) float32."""
        if self.m_null is None:
            raise RuntimeError("Brak m_NULL — wywołaj fit() lub podaj m_null jawnie.")
        M_batch = M[None, ...] if M.ndim == 2 else M
        delta = preprocess_measurements(M_batch) - self.m_null
        X = flatten_measurement(delta, symmetric=True)
        X = self.normalizer.fit_transform(X) if fit_normalizer else self.normalizer.transform(X)
        return X.astype(np.float32)

    # ------------------------------------------------------------------ #
    # Trening                                                             #
    # ------------------------------------------------------------------ #

    def fit(
        self,
        M_train: np.ndarray,  # noqa: N803
        I_train: np.ndarray,  # noqa: N803
        M_val: np.ndarray | None = None,  # noqa: N803
        I_val: np.ndarray | None = None,  # noqa: N803
    ) -> None:
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        if self.m_null is None:
            data0 = M_train[(I_train.sum(axis=(1, 2)) == 0)]
            if data0.shape[0] == 0:
                raise ValueError("Brak próbek Data0 w train — podaj m_null jawnie.")
            self.m_null = estimate_null_measurement(preprocess_measurements(data0))

        X_train = self._features(M_train, fit_normalizer=True)
        y_train = I_train.reshape(I_train.shape[0], -1).astype(np.float32)

        # pos_weight = #pikseli tła / #pikseli wtrąceń na train — kompensuje
        # niezbalansowanie klas pikseli (~2% pozytywnych).
        if self.pos_weight is None:
            n_pos = float(y_train.sum())
            n_neg = float(y_train.size - y_train.sum())
            self.pos_weight = n_neg / max(n_pos, 1.0)

        self.model = self._build_model().to(self._device)
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(self.pos_weight, dtype=torch.float32)
        )
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=self.lr_step, gamma=self.lr_gamma
        )

        generator = torch.Generator().manual_seed(self.random_state)
        train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        # drop_last przy reszcie 1: BatchNorm w trybie train wymaga batcha > 1.
        loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            drop_last=(len(train_ds) % self.batch_size == 1),
        )

        # Walidacja do early stoppingu: tylko próbki z wtrąceniami.
        X_val_t = y_val_t = None
        if M_val is not None and I_val is not None:
            with_phantoms = I_val.sum(axis=(1, 2)) > 0
            if with_phantoms.any():
                X_val = self._features(M_val[with_phantoms])
                y_val = I_val[with_phantoms].reshape(int(with_phantoms.sum()), -1)
                X_val_t = torch.from_numpy(X_val)
                y_val_t = torch.from_numpy(y_val.astype(np.float32))

        history: dict = {"train_loss": [], "val_loss": [], "lr": []}
        best_val = float("inf")
        best_state: dict | None = None
        best_epoch = -1
        epochs_without_improvement = 0
        t_start = time.perf_counter()

        for epoch in range(self.max_epochs):
            self.model.train()
            epoch_loss = 0.0
            n_seen = 0
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * xb.shape[0]
                n_seen += xb.shape[0]
            train_loss = epoch_loss / max(n_seen, 1)
            history["train_loss"].append(train_loss)
            history["lr"].append(float(optimizer.param_groups[0]["lr"]))
            scheduler.step()

            if X_val_t is not None:
                val_loss = self._eval_loss(X_val_t, y_val_t, criterion)
                history["val_loss"].append(val_loss)
                if val_loss < best_val - 1e-6:
                    best_val = val_loss
                    best_state = copy.deepcopy(self.model.state_dict())
                    best_epoch = epoch
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= self.patience:
                        break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        history["best_epoch"] = best_epoch if best_epoch >= 0 else len(history["train_loss"]) - 1
        history["epochs_run"] = len(history["train_loss"])
        history["best_val_loss"] = best_val if best_val < float("inf") else None
        history["train_time_s"] = time.perf_counter() - t_start
        self.history_ = history

        # Dobór progu segmentacji na walidacji (próbki z wtrąceniami, kryterium IoU).
        if M_val is not None and I_val is not None:
            self._tune_threshold(M_val, I_val)

    def _eval_loss(
        self, X: torch.Tensor, y: torch.Tensor, criterion: nn.Module, chunk: int = 512  # noqa: N803
    ) -> float:
        """Strata na zbiorze (bez gradientów, kawałkami — oszczędność RAM)."""
        self.model.eval()
        total = 0.0
        with torch.no_grad():
            for i in range(0, X.shape[0], chunk):
                xb, yb = X[i : i + chunk], y[i : i + chunk]
                total += float(criterion(self.model(xb), yb).item()) * xb.shape[0]
        return total / X.shape[0]

    def _tune_threshold(self, M_val: np.ndarray, I_val: np.ndarray) -> None:  # noqa: N803
        with_phantoms = I_val.sum(axis=(1, 2)) > 0
        if not with_phantoms.any():
            return
        raw = self.predict_batch(M_val[with_phantoms], mode="raw")
        I_pos = I_val[with_phantoms]
        best_thr, best_iou = self.threshold, -1.0
        for thr in np.arange(0.05, 0.96, 0.05):
            score = float(iou_per_sample(I_pos, (raw > thr).astype(np.float64)).mean())
            if score > best_iou:
                best_iou, best_thr = score, float(thr)
        self.threshold = best_thr
        self._val_iou = best_iou

    # ------------------------------------------------------------------ #
    # Predykcja                                                           #
    # ------------------------------------------------------------------ #

    def predict(self, M: np.ndarray, mode: ReconstructionMode = "raw") -> np.ndarray:
        return self.predict_batch(M[None, ...], mode=mode)[0]

    def predict_batch(
        self, M_batch: np.ndarray, mode: ReconstructionMode = "raw", chunk: int = 512  # noqa: N803
    ) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model nie jest wytrenowany — wywołaj fit() lub load().")
        X = self._features(M_batch)
        self.model.eval()
        outs: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, X.shape[0], chunk):
                logits = self.model(torch.from_numpy(X[i : i + chunk]))
                outs.append(torch.sigmoid(logits).numpy())
        raw = np.concatenate(outs, axis=0).reshape(-1, 64, 64).astype(np.float64)
        if mode == "raw":
            return raw
        if mode == "segmented":
            return (raw > self.threshold).astype(np.uint8)
        raise ValueError(f"mode must be 'raw' or 'segmented', got {mode!r}")

    def get_hyperparameters(self) -> dict:
        return {
            "architecture": "MLP",
            "hidden": list(self.hidden),
            "dropout": self.dropout,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "lr_step": self.lr_step,
            "lr_gamma": self.lr_gamma,
            "pos_weight": self.pos_weight,
            "threshold": self.threshold,
            "final_bias_init": self.final_bias_init,
            "random_state": self.random_state,
            "n_parameters": count_parameters(self.model) if self.model is not None else None,
            "best_epoch": self.history_["best_epoch"] if self.history_ else None,
            "epochs_run": self.history_["epochs_run"] if self.history_ else None,
        }

    # ------------------------------------------------------------------ #
    # Serializacja (.pt: wagi + normalizer + m_NULL + próg + historia)    #
    # ------------------------------------------------------------------ #

    def save(self, path: Path | str) -> None:
        """Zapisuje kompletny stan rekonstruktora do pliku .pt."""
        if self.model is None:
            raise RuntimeError("Brak modelu do zapisania — wywołaj fit().")
        payload = {
            "class_name": type(self).__name__,
            "state_dict": self.model.state_dict(),
            "normalizer_mean": self.normalizer.mean_,
            "normalizer_std": self.normalizer.std_,
            "m_null": self.m_null,
            "threshold": self.threshold,
            "pos_weight": self.pos_weight,
            "history": self.history_,
            "init_kwargs": self._init_kwargs(),
        }
        torch.save(payload, Path(path))

    def _init_kwargs(self) -> dict:
        return {
            "hidden": list(self.hidden),
            "dropout": self.dropout,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "lr_step": self.lr_step,
            "lr_gamma": self.lr_gamma,
            "final_bias_init": self.final_bias_init,
            "random_state": self.random_state,
        }

    @classmethod
    def load(cls, path: Path | str) -> "MLPReconstructor":
        """Odtwarza rekonstruktor z pliku .pt zapisanego przez `save`."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        kwargs = payload["init_kwargs"]
        kwargs["hidden"] = tuple(kwargs["hidden"])
        obj = cls(**kwargs)
        obj.m_null = payload["m_null"]
        obj.threshold = payload["threshold"]
        obj.pos_weight = payload["pos_weight"]
        obj.history_ = payload["history"]
        obj.normalizer.mean_ = payload["normalizer_mean"]
        obj.normalizer.std_ = payload["normalizer_std"]
        obj.model = obj._build_model()
        obj.model.load_state_dict(payload["state_dict"])
        obj.model.eval()
        return obj
