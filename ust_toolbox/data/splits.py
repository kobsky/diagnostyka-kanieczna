"""Stratyfikowany split datasetu UST po liczbie fantomów (Data0/1/2/3)."""
from __future__ import annotations

import numpy as np


def stratified_split(
    n_phantoms: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stratyfikowany split (train/val/test) po klasie liczności fantomów.

    Kluczowe ze względu na silne niezbalansowanie (361/77/2835/999) — losowy
    split mógłby pozostawić Data1 (n=77) prawie pustym w val/test.

    Procedura: dla każdej klasy c ∈ {0,1,2,3} osobno mieszamy indeksy (z
    seedem) i dzielimy zgodnie z proporcjami; gwarantujemy co najmniej
    1 próbkę w val i test, jeśli klasa ma >=2 próbek.

    Returns:
        (train_idx, val_idx, test_idx) — posortowane.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(
            f"Proporcje muszą sumować się do 1: "
            f"{train_ratio} + {val_ratio} + {test_ratio}"
        )

    rng = np.random.default_rng(random_state)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []

    for c in np.unique(n_phantoms):
        idx_c = np.where(n_phantoms == c)[0]
        rng.shuffle(idx_c)
        n = len(idx_c)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        # Gwarancja: jeśli n >= 2, val i test mają min. 1 próbkę.
        if n >= 2:
            n_val = max(n_val, 1)
        n_test = n - n_train - n_val
        if n_test < 1 and n >= 3:
            n_test = 1
            n_train = n - n_val - n_test
        train_parts.append(idx_c[:n_train])
        val_parts.append(idx_c[n_train : n_train + n_val])
        test_parts.append(idx_c[n_train + n_val : n_train + n_val + n_test])

    train_idx = np.sort(np.concatenate(train_parts))
    val_idx = np.sort(np.concatenate(val_parts))
    test_idx = np.sort(np.concatenate(test_parts))
    return train_idx, val_idx, test_idx


def class_distribution(indices: np.ndarray, n_phantoms: np.ndarray) -> dict:
    """Liczność każdej klasy fantomów w podzbiorze indeksów."""
    sub = n_phantoms[indices]
    return {int(c): int((sub == c).sum()) for c in np.unique(n_phantoms)}
