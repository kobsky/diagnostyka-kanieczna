"""
Narzędzia transformacji DCT blokowej dla metody BWTR (Wykład 3).

Obraz dzielony na bloki block_size×block_size, każdy transformowany niezależnie
do bazy DCT (orthonormal). Zachowujemy `n_coefficients` najistotniejszych
współczynników w kolejności zigzag (klasyczne ordering JPEG), reszta zerowana.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn


def get_zigzag_indices(block_size: int) -> list[tuple[int, int]]:
    """
    Zigzag scan dla bloku block_size × block_size (kolejność JPEG).
    Pierwsze pięć dla bs=8: [(0,0), (0,1), (1,0), (2,0), (1,1)].
    """
    indices: list[tuple[int, int]] = []
    n = block_size
    for d in range(2 * n - 1):
        if d % 2 == 0:
            # przekątna w górę-prawo: i maleje, j rośnie.
            i_start = min(d, n - 1)
            i_end = max(0, d - n + 1) - 1  # exclusive
            for i in range(i_start, i_end, -1):
                j = d - i
                if 0 <= j < n:
                    indices.append((i, j))
        else:
            # przekątna w dół-lewo: i rośnie, j maleje.
            i_start = max(0, d - n + 1)
            i_end = min(d, n - 1) + 1
            for i in range(i_start, i_end):
                j = d - i
                if 0 <= j < n:
                    indices.append((i, j))
    return indices


def _block_dct_matrix(block_size: int) -> np.ndarray:
    """Macierz B (bs², bs²) taka że vec(DCT(X)) = B @ vec(X), norm='ortho'."""
    bs = block_size
    B = np.zeros((bs * bs, bs * bs), dtype=np.float64)
    for i in range(bs * bs):
        e = np.zeros((bs, bs))
        e[i // bs, i % bs] = 1.0
        B[:, i] = dctn(e, norm="ortho").ravel()
    return B


def dct_block_compress(
    image: np.ndarray,
    block_size: int = 8,
    n_coefficients: int = 3,
) -> tuple[np.ndarray, dict]:
    """
    Kompresja DCT blokowa: każdy blok → n_coefficients zachowanych w zigzag.

    Returns:
        coefficients: (n_blocks_y, n_blocks_x, n_coefficients).
        metadata: parametry potrzebne do dekompresji.
    """
    H, W = image.shape
    bs = block_size
    if H % bs != 0 or W % bs != 0:
        raise ValueError(f"Wymiary obrazu {image.shape} niepodzielne przez block_size={bs}")
    nby = H // bs
    nbx = W // bs
    zigzag = get_zigzag_indices(bs)[:n_coefficients]
    coeffs = np.zeros((nby, nbx, n_coefficients), dtype=np.float64)
    for by in range(nby):
        for bx in range(nbx):
            block = image[by * bs : (by + 1) * bs, bx * bs : (bx + 1) * bs]
            block_dct = dctn(block, norm="ortho")
            for k, (zr, zc) in enumerate(zigzag):
                coeffs[by, bx, k] = block_dct[zr, zc]
    metadata = {
        "block_size": bs,
        "n_coefficients": n_coefficients,
        "image_shape": image.shape,
        "zigzag_indices": zigzag,
    }
    return coeffs, metadata


def dct_block_decompress(
    coefficients: np.ndarray,
    metadata: dict,
) -> np.ndarray:
    """Inverse: kept coefs → place w zigzag positions → IDCT per blok → image."""
    bs = metadata["block_size"]
    n_coefs = metadata["n_coefficients"]
    H, W = metadata["image_shape"]
    zigzag = metadata["zigzag_indices"]
    nby = H // bs
    nbx = W // bs
    image = np.zeros((H, W), dtype=np.float64)
    for by in range(nby):
        for bx in range(nbx):
            block_dct = np.zeros((bs, bs), dtype=np.float64)
            for k, (zr, zc) in enumerate(zigzag):
                block_dct[zr, zc] = coefficients[by, bx, k]
            image[by * bs : (by + 1) * bs, bx * bs : (bx + 1) * bs] = idctn(
                block_dct, norm="ortho"
            )
    return image


def build_compression_matrix(
    image_shape: tuple[int, int] = (64, 64),
    block_size: int = 8,
    n_coefficients: int = 3,
) -> np.ndarray:
    """
    Macierz D taka że b = D @ image.ravel() (kolejność: row-major po blokach,
    w każdym bloku po zigzag). Shape: (n_blocks * n_coefs, H * W).
    """
    H, W = image_shape
    bs = block_size
    nby = H // bs
    nbx = W // bs
    zigzag = get_zigzag_indices(bs)[:n_coefficients]
    B = _block_dct_matrix(bs)
    D = np.zeros((nby * nbx * n_coefficients, H * W), dtype=np.float64)
    for by in range(nby):
        for bx in range(nbx):
            block_idx = by * nbx + bx
            for k, (zr, zc) in enumerate(zigzag):
                local_k = zr * bs + zc
                row = block_idx * n_coefficients + k
                # Wpisz wagi DCT dla tego współczynnika do pikseli bloku.
                for ii in range(bs):
                    for jj in range(bs):
                        pix = (by * bs + ii) * W + (bx * bs + jj)
                        D[row, pix] = B[local_k, ii * bs + jj]
    return D


def build_decompression_matrix(
    image_shape: tuple[int, int] = (64, 64),
    block_size: int = 8,
    n_coefficients: int = 3,
) -> np.ndarray:
    """
    Macierz D_inv taka że image.ravel() = D_inv @ b (rzut ortogonalny).
    Dla orthonormal DCT: D_inv = D.T (testowane w `test_decompression_is_transpose`).
    """
    return build_compression_matrix(image_shape, block_size, n_coefficients).T
