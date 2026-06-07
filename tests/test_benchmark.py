"""Testy pętli benchmarkowej."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ust_toolbox.evaluation.benchmark import (
    benchmark_summary_table,
    run_benchmark,
)


def _toy_dataset(k: int = 30, seed: int = 1):
    rng = np.random.default_rng(seed)
    M = rng.random((k, 21, 21))
    masks = np.zeros((k, 64, 64))
    # Każda próbka ma fantom w losowym miejscu, plus rosnąca klasa.
    for i in range(k):
        cy, cx = rng.integers(10, 54, size=2)
        masks[i, cy - 3 : cy + 3, cx - 3 : cx + 3] = 1.0
    n_phantoms = np.tile([0, 1, 2, 3], (k // 4) + 1)[:k]
    return M, masks, n_phantoms


def test_benchmark_with_dummy_reconstructor(dummy_reconstructor) -> None:
    M, masks, n_ph = _toy_dataset(k=20)
    df = run_benchmark(
        {"dummy": dummy_reconstructor}, M, masks, n_ph, verbose=False,
    )
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    # IoU dla losowej maski powinno być bardzo niskie (≤ 0.1).
    iou_all = df[df["n_phantoms_class"] == "all"]["iou"].iloc[0]
    assert iou_all < 0.1


def test_benchmark_dataframe_structure(dummy_reconstructor) -> None:
    M, masks, n_ph = _toy_dataset(k=12)
    df = run_benchmark(
        {"dummy": dummy_reconstructor}, M, masks, n_ph, verbose=False,
    )
    expected = {
        "method", "n_phantoms_class", "iou", "dice", "ssim", "mse",
        "phantom_error", "time_per_sample_ms", "n_samples",
    }
    assert expected.issubset(set(df.columns))


def test_benchmark_per_class_rows(dummy_reconstructor) -> None:
    M, masks, n_ph = _toy_dataset(k=20)
    df = run_benchmark(
        {"dummy": dummy_reconstructor}, M, masks, n_ph,
        per_class=True, verbose=False,
    )
    classes = sorted({int(c) for c in np.unique(n_ph)})
    rows_classes = df[df["method"] == "dummy"]["n_phantoms_class"].tolist()
    assert "all" in rows_classes
    for c in classes:
        assert c in rows_classes


def test_benchmark_deterministic(dummy_reconstructor) -> None:
    M, masks, n_ph = _toy_dataset(k=15)
    df1 = run_benchmark(
        {"dummy": dummy_reconstructor}, M, masks, n_ph,
        per_class=False, verbose=False,
    )
    df2 = run_benchmark(
        {"dummy": dummy_reconstructor}, M, masks, n_ph,
        per_class=False, verbose=False,
    )
    # Wszystkie metryki muszą być identyczne (time_per_sample_ms może się
    # różnić, więc wykluczamy).
    cols = ["iou", "dice", "ssim", "mse"]
    assert np.allclose(df1[cols].values, df2[cols].values)


def test_summary_table_format(dummy_reconstructor) -> None:
    M, masks, n_ph = _toy_dataset(k=10)
    df = run_benchmark(
        {"dummy": dummy_reconstructor}, M, masks, n_ph, verbose=False,
    )
    md = benchmark_summary_table(df)
    assert "| Metoda |" in md
    assert "dummy" in md
