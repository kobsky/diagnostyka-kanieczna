"""Testy loadera USTDataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ust_toolbox.data.loader import USTDataset

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def dataset() -> USTDataset:
    return USTDataset(data_dir=DATA_DIR)


def test_dataset_length(dataset: USTDataset) -> None:
    assert len(dataset) == 4272


def test_shapes(dataset: USTDataset) -> None:
    assert dataset.measurements.shape == (4272, 21, 21)
    assert dataset.masks.shape == (4272, 64, 64)
    assert dataset.n_phantoms.shape == (4272,)


def test_binarization(dataset: USTDataset) -> None:
    uniques = np.unique(dataset.masks)
    assert set(uniques.tolist()) == {0.0, 1.0}


def test_diagonals_zero(dataset: USTDataset) -> None:
    diag = np.diagonal(dataset.measurements, axis1=1, axis2=2)
    assert diag.sum() == 0.0


def test_class_counts(dataset: USTDataset) -> None:
    counts = [int((dataset.n_phantoms == n).sum()) for n in range(4)]
    assert counts == [361, 77, 2835, 999]


def test_get_by_class(dataset: USTDataset) -> None:
    meas, masks = dataset.get_by_class(1)
    assert meas.shape == (77, 21, 21)
    assert masks.shape == (77, 64, 64)


def test_summary_structure(dataset: USTDataset) -> None:
    s = dataset.summary()
    assert set(s.keys()) == {
        "n_total",
        "n_per_class",
        "measurement_range",
        "mask_pixels_per_class",
    }
    assert s["n_total"] == 4272
    assert s["n_per_class"] == {0: 361, 1: 77, 2: 2835, 3: 999}
