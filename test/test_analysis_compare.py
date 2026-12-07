"""Tests for multifunbrain.analysis.compare (cross-result matrix / vector comparison)."""

from __future__ import annotations

import numpy as np
import pytest

from multifunbrain.analysis import (
    align_matrices,
    align_vectors,
    matrix_difference_stats,
    roi_matrix_change,
    vector_difference_stats,
)
from multifunbrain.analysis.compare import common_indices


def _sym(rng, n):
    m = rng.uniform(-1, 1, (n, n))
    m = (m + m.T) / 2
    np.fill_diagonal(m, 0.0)
    return m


def test_common_indices_positions():
    common, pa, pb = common_indices([5, 1, 3, 9], [3, 4, 5, 1])
    assert common.tolist() == [1, 3, 5]
    assert np.array_equal(np.array([5, 1, 3, 9])[pa], common)
    assert np.array_equal(np.array([3, 4, 5, 1])[pb], common)


def test_common_indices_rejects_duplicates():
    with pytest.raises(ValueError):
        common_indices([1, 1, 2], [1, 2])


def test_align_matrices_pairs_same_regions():
    # A keeps atlas regions 0..4, B dropped region 2 and stores rows in another order.
    rng = np.random.default_rng(0)
    full = _sym(rng, 5)
    idx_a = [0, 1, 2, 3, 4]
    idx_b = [4, 3, 1, 0]
    mat_b = full[np.ix_(idx_b, idx_b)]
    common, A, B = align_matrices(full, idx_a, mat_b, idx_b)
    assert common.tolist() == [0, 1, 3, 4]
    assert np.allclose(A, B)  # same underlying matrix → identical once aligned


def test_align_matrices_shape_check():
    with pytest.raises(ValueError):
        align_matrices(np.zeros((3, 3)), [0, 1], np.zeros((2, 2)), [0, 1])


def test_matrix_difference_stats_identical_and_shifted():
    rng = np.random.default_rng(1)
    A = _sym(rng, 8)
    same = matrix_difference_stats(A, A)
    assert same["n_pairs"] == 28
    assert same["pearson_r"] == pytest.approx(1.0)
    assert same["mean_abs_diff"] == 0.0
    assert same["sign_flip_fraction"] == 0.0

    B = A + 0.1
    np.fill_diagonal(B, 0.0)
    st = matrix_difference_stats(A, B)
    assert st["mean_diff"] == pytest.approx(0.1)
    assert st["max_abs_diff"] == pytest.approx(0.1)
    assert st["pearson_r"] == pytest.approx(1.0)

    flipped = matrix_difference_stats(A, -A)
    assert flipped["sign_flip_fraction"] == pytest.approx(1.0)
    assert flipped["pearson_r"] == pytest.approx(-1.0)


def test_matrix_difference_stats_ignores_nan_pairs():
    A = np.array([[0, 0.5, np.nan], [0.5, 0, 0.2], [np.nan, 0.2, 0]])
    B = np.array([[0, 0.7, 0.3], [0.7, 0, 0.2], [0.3, 0.2, 0]])
    st = matrix_difference_stats(A, B)
    assert st["n_pairs"] == 2  # the (0, 2) pair is NaN in A → excluded, not zero-filled
    assert st["mean_abs_diff"] == pytest.approx(0.1)
    assert np.isnan(st["pearson_r"])  # 2 pairs → correlation undefined


def test_roi_matrix_change():
    A = np.zeros((3, 3))
    B = np.array([[0, 0.4, 0.0], [0.4, 0, 0.0], [0.0, 0.0, 0]])
    out = roi_matrix_change(A, B)
    assert out.tolist() == pytest.approx([0.2, 0.2, 0.0])
    assert roi_matrix_change(B, A, signed=True).tolist() == pytest.approx([-0.2, -0.2, 0.0])
    C = B.copy()
    C[2, :] = C[:, 2] = np.nan
    assert np.isnan(roi_matrix_change(A, C)[2])


def test_align_and_compare_vectors():
    common, a, b = align_vectors([1.0, 2.0, 3.0], [10, 20, 30], [3.5, 1.5], [30, 10])
    assert common.tolist() == [10, 30]
    assert a.tolist() == [1.0, 3.0] and b.tolist() == [1.5, 3.5]
    st = vector_difference_stats(a, b)
    assert st["n"] == 2 and st["mean_diff"] == pytest.approx(0.5)
