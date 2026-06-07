"""Testy narzędzi DCT blokowej."""
from __future__ import annotations

import numpy as np

from ust_toolbox.reconstructors.bwtr_dct import (
    build_compression_matrix,
    build_decompression_matrix,
    dct_block_compress,
    dct_block_decompress,
    get_zigzag_indices,
)


def test_zigzag_indices_first_elements() -> None:
    z = get_zigzag_indices(8)
    assert z[:5] == [(0, 0), (0, 1), (1, 0), (2, 0), (1, 1)]


def test_zigzag_indices_count() -> None:
    assert len(get_zigzag_indices(8)) == 64
    assert len(get_zigzag_indices(4)) == 16


def test_dct_compress_decompress_full() -> None:
    rng = np.random.default_rng(0)
    img = rng.random((64, 64))
    coeffs, meta = dct_block_compress(img, block_size=8, n_coefficients=64)
    rec = dct_block_decompress(coeffs, meta)
    assert np.allclose(rec, img, atol=1e-9)


def test_dct_compress_decompress_lossy() -> None:
    # Obraz z fantomem: prosty blob.
    img = np.zeros((64, 64))
    yy, xx = np.mgrid[0:64, 0:64]
    img += np.exp(-((yy - 32) ** 2 + (xx - 40) ** 2) / 50.0)
    coeffs, meta = dct_block_compress(img, block_size=8, n_coefficients=3)
    rec = dct_block_decompress(coeffs, meta)
    mse = float(((img - rec) ** 2).mean())
    assert mse < 0.1


def test_compression_matrix_shape() -> None:
    D = build_compression_matrix((64, 64), block_size=8, n_coefficients=3)
    assert D.shape == (192, 4096)


def test_compression_matrix_equals_explicit() -> None:
    rng = np.random.default_rng(1)
    img = rng.random((64, 64))
    D = build_compression_matrix((64, 64), block_size=8, n_coefficients=3)
    b_matrix = D @ img.ravel()
    coeffs, _ = dct_block_compress(img, block_size=8, n_coefficients=3)
    b_func = coeffs.ravel()
    assert np.allclose(b_matrix, b_func, atol=1e-10)


def test_decompression_is_transpose() -> None:
    D = build_compression_matrix((64, 64), block_size=8, n_coefficients=3)
    D_inv = build_decompression_matrix((64, 64), block_size=8, n_coefficients=3)
    assert np.allclose(D_inv, D.T, atol=1e-10)


def test_compression_idempotent_projection() -> None:
    D = build_compression_matrix((32, 32), block_size=8, n_coefficients=3)
    D_inv = D.T
    P = D_inv @ D  # (1024, 1024)
    # Test idempotencji: P @ P == P (na losowym wektorze, bo macierz duża).
    rng = np.random.default_rng(2)
    x = rng.random(P.shape[0])
    Px = P @ x
    P2x = P @ Px
    assert np.allclose(Px, P2x, atol=1e-10)
