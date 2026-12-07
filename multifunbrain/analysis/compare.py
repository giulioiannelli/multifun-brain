"""Compare two results' matrices and per-region values ROI-to-ROI.

Two results (different bands, tasks, groups, subjects…) generally keep different
region sets: each drops its own dead regions, and a filtered network may also
drop disconnected nodes. Everything here is therefore keyed by the **original
atlas index** of each row: :func:`align_matrices` / :func:`align_vectors` restrict
both sides to the regions they share, in ascending atlas order, so element
``[i, j]`` of A and of B always refers to the same pair of regions.

Missing values stay ``NaN`` (never zero-filled): statistics only use the entries
that are finite on *both* sides.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr

__all__ = [
    "align_matrices",
    "align_vectors",
    "common_indices",
    "matrix_difference_stats",
    "roi_matrix_change",
    "vector_difference_stats",
]


def common_indices(
    idx_a: Sequence[int], idx_b: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared atlas indices and where each sits in A and in B.

    Returns ``(common, pos_a, pos_b)``: ``common`` is sorted ascending, and
    ``idx_a[pos_a[k]] == idx_b[pos_b[k]] == common[k]``.
    """
    a = np.asarray(idx_a, dtype=int)
    b = np.asarray(idx_b, dtype=int)
    if len(set(a.tolist())) != a.size or len(set(b.tolist())) != b.size:
        raise ValueError("atlas indices must be unique within each side")
    common = np.intersect1d(a, b)
    where_a = {int(v): i for i, v in enumerate(a)}
    where_b = {int(v): i for i, v in enumerate(b)}
    pos_a = np.array([where_a[int(c)] for c in common], dtype=int)
    pos_b = np.array([where_b[int(c)] for c in common], dtype=int)
    return common, pos_a, pos_b


def align_matrices(
    mat_a: np.ndarray,
    idx_a: Sequence[int],
    mat_b: np.ndarray,
    idx_b: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Restrict two square matrices to their shared regions.

    ``idx_a[i]`` is the atlas index of row/column ``i`` of *mat_a* (same for B).
    Returns ``(common, A, B)`` with ``A``/``B`` of shape ``(len(common),) * 2``.
    """
    mat_a = np.asarray(mat_a, dtype=float)
    mat_b = np.asarray(mat_b, dtype=float)
    for name, m, idx in (("A", mat_a, idx_a), ("B", mat_b, idx_b)):
        if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] != len(idx):
            raise ValueError(f"matrix {name} must be square and match its index list")
    common, pa, pb = common_indices(idx_a, idx_b)
    return common, mat_a[np.ix_(pa, pa)], mat_b[np.ix_(pb, pb)]


def align_vectors(
    val_a: Sequence[float],
    idx_a: Sequence[int],
    val_b: Sequence[float],
    idx_b: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Restrict two per-region vectors to their shared regions: ``(common, a, b)``."""
    va = np.asarray(val_a, dtype=float)
    vb = np.asarray(val_b, dtype=float)
    if va.shape != (len(idx_a),) or vb.shape != (len(idx_b),):
        raise ValueError("each value vector must match its index list")
    common, pa, pb = common_indices(idx_a, idx_b)
    return common, va[pa], vb[pb]


def _paired(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(a) & np.isfinite(b)
    return a[ok], b[ok]


def _corrs(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Pearson / Spearman, NaN when undefined (too few points or a constant side)."""
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan"), float("nan")
    return float(pearsonr(a, b)[0]), float(spearmanr(a, b)[0])


def matrix_difference_stats(A: np.ndarray, B: np.ndarray) -> dict[str, float]:
    """Summary of how two aligned symmetric matrices differ (upper triangle only).

    Keys: ``n_pairs`` (finite on both sides), ``pearson_r`` / ``spearman_rho``
    between the edge weights, ``mean_a`` / ``mean_b``, ``mean_diff`` (B − A),
    ``mean_abs_diff``, ``rms_diff``, ``max_abs_diff``, ``rel_frobenius``
    (‖B − A‖ / mean(‖A‖, ‖B‖)) and ``sign_flip_fraction`` (pairs non-zero on both
    sides whose sign differs — meaningful for signed correlations).
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.shape != B.shape or A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A and B must be aligned square matrices of the same shape")
    iu = np.triu_indices(A.shape[0], k=1)
    a, b = _paired(A[iu], B[iu])
    nan = float("nan")
    if a.size == 0:
        return {"n_pairs": 0, "pearson_r": nan, "spearman_rho": nan, "mean_a": nan,
                "mean_b": nan, "mean_diff": nan, "mean_abs_diff": nan, "rms_diff": nan,
                "max_abs_diff": nan, "rel_frobenius": nan, "sign_flip_fraction": nan}
    d = b - a
    r, rho = _corrs(a, b)
    norm = 0.5 * (np.linalg.norm(a) + np.linalg.norm(b))
    nz = (a != 0) & (b != 0)
    return {
        "n_pairs": int(a.size),
        "pearson_r": r,
        "spearman_rho": rho,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(d.mean()),
        "mean_abs_diff": float(np.abs(d).mean()),
        "rms_diff": float(np.sqrt(np.mean(d**2))),
        "max_abs_diff": float(np.abs(d).max()),
        "rel_frobenius": float(np.linalg.norm(d) / norm) if norm > 0 else nan,
        "sign_flip_fraction": float(np.mean(np.sign(a[nz]) != np.sign(b[nz]))) if nz.any() else nan,
    }


def roi_matrix_change(A: np.ndarray, B: np.ndarray, *, signed: bool = False) -> np.ndarray:
    """Per-region connectivity change over each row's other regions.

    ``signed=False`` (default): mean ``|B − A|`` — how much the region's links
    changed, whatever the direction. ``signed=True``: mean ``B − A`` — positive
    when the region is on average more strongly connected in B. The diagonal and
    non-finite entries are ignored; a region with no finite pair gets ``NaN``.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    d = B - A if signed else np.abs(B - A)
    np.fill_diagonal(d, np.nan)
    out = np.full(d.shape[0], np.nan)
    for i, row in enumerate(d):
        finite = row[np.isfinite(row)]
        if finite.size:
            out[i] = finite.mean()
    return out


def vector_difference_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Paired summary of two aligned per-region vectors (finite on both sides)."""
    a, b = _paired(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    nan = float("nan")
    if a.size == 0:
        return {"n": 0, "pearson_r": nan, "spearman_rho": nan, "mean_a": nan,
                "mean_b": nan, "mean_diff": nan, "mean_abs_diff": nan}
    r, rho = _corrs(a, b)
    d = b - a
    return {
        "n": int(a.size),
        "pearson_r": r,
        "spearman_rho": rho,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(d.mean()),
        "mean_abs_diff": float(np.abs(d).mean()),
    }
