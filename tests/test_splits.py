"""Testy stratyfikowanego splitu danych."""
from __future__ import annotations

import numpy as np
import pytest

from ust_toolbox.data.splits import class_distribution, stratified_split

# Symulujemy realne liczności (361/77/2835/999 = 4272).
COUNTS = (361, 77, 2835, 999)


@pytest.fixture(scope="module")
def n_phantoms() -> np.ndarray:
    return np.concatenate(
        [np.full(c, i, dtype=np.int64) for i, c in enumerate(COUNTS)]
    )


def test_split_proportions(n_phantoms: np.ndarray) -> None:
    tr, va, te = stratified_split(n_phantoms)
    n = len(n_phantoms)
    assert abs(len(tr) - 0.70 * n) < 10
    assert abs(len(va) - 0.15 * n) < 10
    assert abs(len(te) - 0.15 * n) < 10


def test_no_overlap(n_phantoms: np.ndarray) -> None:
    tr, va, te = stratified_split(n_phantoms)
    assert len(np.intersect1d(tr, va)) == 0
    assert len(np.intersect1d(tr, te)) == 0
    assert len(np.intersect1d(va, te)) == 0


def test_all_covered(n_phantoms: np.ndarray) -> None:
    tr, va, te = stratified_split(n_phantoms)
    all_idx = np.sort(np.concatenate([tr, va, te]))
    assert np.array_equal(all_idx, np.arange(len(n_phantoms)))


def test_stratification_each_class(n_phantoms: np.ndarray) -> None:
    tr, va, te = stratified_split(n_phantoms)
    for c, total in enumerate(COUNTS):
        d_tr = (n_phantoms[tr] == c).sum()
        d_va = (n_phantoms[va] == c).sum()
        d_te = (n_phantoms[te] == c).sum()
        # Tolerancja 5% liczności klasy (lub 2 próbki, zależnie co większe).
        tol = max(2, int(0.05 * total))
        assert abs(d_tr - 0.70 * total) <= tol
        assert abs(d_va - 0.15 * total) <= tol
        assert abs(d_te - 0.15 * total) <= tol


def test_class_1_in_all_splits(n_phantoms: np.ndarray) -> None:
    tr, va, te = stratified_split(n_phantoms)
    d_va = (n_phantoms[va] == 1).sum()
    d_te = (n_phantoms[te] == 1).sum()
    assert d_va >= 5
    assert d_te >= 5


def test_deterministic_with_seed(n_phantoms: np.ndarray) -> None:
    s1 = stratified_split(n_phantoms, random_state=42)
    s2 = stratified_split(n_phantoms, random_state=42)
    for a, b in zip(s1, s2):
        assert np.array_equal(a, b)


def test_class_distribution(n_phantoms: np.ndarray) -> None:
    tr, _va, _te = stratified_split(n_phantoms)
    d = class_distribution(tr, n_phantoms)
    assert set(d.keys()) == {0, 1, 2, 3}
    assert sum(d.values()) == len(tr)
