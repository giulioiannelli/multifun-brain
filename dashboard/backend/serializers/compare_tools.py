"""Compare-tab tools beyond the hierarchy: matrices and node metrics, A vs B.

Both tools take two result selections (any dataset / band / task / group /
subject), align them ROI-to-ROI by **original atlas index** through
:mod:`multifunbrain.analysis.compare`, and return JSON for side-by-side views:

* ``compare_matrices_spec`` — the two matrices on the shared region set (signed
  correlation, its MP-cleaned version, or the filtered network's weights), their
  difference ``B − A``, edge-level summary statistics and the per-region change.
* ``compare_nodes_spec`` — one node metric (strength, degree, …) per region for
  A and B, its difference, and the two results' global metrics.

Regions missing on one side are dropped from the comparison; nodes absent from a
filtered network stay ``NaN`` (shown blank, excluded from statistics) — never 0.
"""

from __future__ import annotations

import numpy as np

from multifunbrain.analysis.compare import (
    align_matrices,
    align_vectors,
    matrix_difference_stats,
    roi_matrix_change,
    vector_difference_stats,
)

from ..atlas import display_group
from ..catalog import dataset_dir
from ..encode import clean
from ..graphs import derive_graph
from ..loaders import get_results
from ..remap import surviving_labels
from .descriptive import _mp_cleaned

MATRIX_SOURCES = ("correlation", "cleaned", "network")
_PREFERRED_FILTERS = ("absolute", "partial_correlation")


def _resolve(dataset: str, label: str):
    directory = dataset_dir(dataset)
    if directory is None:
        return None
    try:
        return get_results(directory)[label]
    except KeyError:
        return None


def _pick_filter(result_a, result_b, requested: str | None) -> str | None:
    """A filter both results carry: *requested* if possible, else a sensible default."""
    shared = [f for f in result_a.network_analyses if f in result_b.network_analyses]
    if requested in shared:
        return requested
    for f in _PREFERRED_FILTERS:
        if f in shared:
            return f
    return shared[0] if shared else None


def _network_matrix(result, fname: str) -> np.ndarray:
    """Filtered-network weights over the surviving regions.

    Rows/columns of regions absent from the network are ``NaN``; an absent edge
    between two present regions is 0 (no connection).
    """
    n = len(surviving_labels(result))
    graph, _ = derive_graph(result, fname, "filter")
    present = [int(v) for v in graph.nodes() if 0 <= int(v) < n]
    mat = np.full((n, n), np.nan)
    if present:
        idx = np.array(present, dtype=int)
        mat[np.ix_(idx, idx)] = 0.0
        for u, v, d in graph.edges(data=True):
            w = float(d.get("weight", 1.0))
            mat[int(u), int(v)] = mat[int(v), int(u)] = w
    return mat


def _source_matrix(result, source: str, fname: str | None) -> tuple[np.ndarray | None, str | None]:
    if source == "network":
        if fname is None:
            return None, "the two results share no filtered network"
        return _network_matrix(result, fname), None
    if result.corr_prepared is None:
        return None, f"{result.label}: no correlation matrix stored"
    if source == "cleaned":
        mc = _mp_cleaned(result)
        if mc is None:
            return None, f"{result.label}: MP cleaning needs gamma, not set for this result"
        return np.asarray(mc[0], dtype=float), None
    return np.asarray(result.corr_prepared, dtype=float), None


def _atlas_nodes(result) -> list[dict]:
    """Surviving-region descriptors with the display group (Yeo-7 / lobe) attached."""
    nodes = []
    for nd in surviving_labels(result):
        group, colour = display_group(nd)
        nodes.append({**nd, "group": group, "group_color": colour})
    return nodes


def _ordered(common: np.ndarray, by_index: dict[int, dict], order: str) -> np.ndarray:
    """Permutation of *common* positions: atlas order, or grouped by network."""
    if order != "network":
        return np.arange(len(common))
    keys = [(by_index[int(c)]["group"], int(c)) for c in common]
    return np.array(sorted(range(len(common)), key=lambda i: keys[i]), dtype=int)


def _node_payload(common, by_index) -> dict:
    nodes = [by_index[int(c)] for c in common]
    return {
        "atlas_index": [int(c) for c in common],
        "names": [nd["short"] for nd in nodes],
        "groups": [nd["group"] for nd in nodes],
        "group_colors": [nd["group_color"] for nd in nodes],
    }


def _is_schaefer(result) -> bool:
    return int(getattr(result, "n_regions_original", 0)) == 100


def _err(kind: str, msg: str) -> dict:
    return {"kind": kind, "error": msg}


def compare_matrices_spec(
    dataset_a: str, label_a: str, dataset_b: str, label_b: str,
    *, source: str = "correlation", filter_name: str | None = None, order: str = "atlas",
) -> dict:
    """Side-by-side matrices of two results on their shared regions, plus ``B − A``."""
    kind = "compare_matrices"
    ra, rb = _resolve(dataset_a, label_a), _resolve(dataset_b, label_b)
    if ra is None or rb is None:
        return _err(kind, "unknown result selection")
    source = source if source in MATRIX_SOURCES else "correlation"
    fname = _pick_filter(ra, rb, filter_name) if source == "network" else None

    mat_a, err_a = _source_matrix(ra, source, fname)
    mat_b, err_b = _source_matrix(rb, source, fname)
    if err_a or err_b:
        return _err(kind, err_a or err_b)

    nodes_a, nodes_b = _atlas_nodes(ra), _atlas_nodes(rb)
    if len(nodes_a) != mat_a.shape[0] or len(nodes_b) != mat_b.shape[0]:
        return _err(kind, "region labels do not match the stored matrix size")
    by_index = {int(nd["index"]): nd for nd in nodes_b}
    by_index.update({int(nd["index"]): nd for nd in nodes_a})
    common, A, B = align_matrices(
        mat_a, [nd["index"] for nd in nodes_a], mat_b, [nd["index"] for nd in nodes_b]
    )
    if len(common) < 3:
        return _err(kind, f"only {len(common)} regions in common")
    perm = _ordered(common, by_index, order)
    common, A, B = common[perm], A[np.ix_(perm, perm)], B[np.ix_(perm, perm)]

    D = B - A
    both = np.concatenate([A[np.isfinite(A)], B[np.isfinite(B)]])
    lo = float(both.min()) if both.size else 0.0
    hi = float(both.max()) if both.size else 1.0
    signed = lo < 0
    zmax = max(abs(lo), abs(hi)) or 1.0
    finite_d = np.abs(D[np.isfinite(D)])
    dmax = float(finite_d.max()) if finite_d.size else 1.0

    return clean({
        "kind": kind,
        "label_a": ra.label,
        "label_b": rb.label,
        "source": source,
        "filter": fname,
        "order": order,
        "n": int(len(common)),
        "n_only_a": int(len(nodes_a) - len(common)),
        "n_only_b": int(len(nodes_b) - len(common)),
        **_node_payload(common, by_index),
        "a": A,
        "b": B,
        "diff": D,
        "zmin": -zmax if signed else 0.0,
        "zmax": zmax,
        "signed": bool(signed),
        "dmax": dmax or 1.0,
        "stats": matrix_difference_stats(A, B),
        "roi_change": roi_matrix_change(A, B),
        "roi_shift": roi_matrix_change(A, B, signed=True),
        "brain_available": _is_schaefer(ra) and _is_schaefer(rb),
    })


def compare_nodes_spec(
    dataset_a: str, label_a: str, dataset_b: str, label_b: str,
    *, filter_name: str | None = None, metric: str = "strength",
) -> dict:
    """One node metric per shared region for A and B, plus both global-metric sets."""
    kind = "compare_nodes"
    ra, rb = _resolve(dataset_a, label_a), _resolve(dataset_b, label_b)
    if ra is None or rb is None:
        return _err(kind, "unknown result selection")
    fname = _pick_filter(ra, rb, filter_name)
    if fname is None:
        return _err(kind, "the two results share no analysed network")
    na, nb = ra.network_analyses[fname], rb.network_analyses[fname]
    df_a, df_b = na.get("node_metrics"), nb.get("node_metrics")
    if df_a is None or df_b is None or df_a.empty or df_b.empty:
        return _err(kind, "node metrics missing for one of the results")

    metrics = [c for c in df_a.columns if c in df_b.columns]
    if metric not in metrics:
        metric = "strength" if "strength" in metrics else metrics[0]

    nodes_a, nodes_b = _atlas_nodes(ra), _atlas_nodes(rb)
    by_index = {int(nd["index"]): nd for nd in nodes_b}
    by_index.update({int(nd["index"]): nd for nd in nodes_a})

    def atlas_idx(df, nodes):
        # node_metrics is indexed by survivor position (nodes dropped by the
        # filter are absent), mapped here to atlas indices.
        pos = [int(p) for p in df.index if 0 <= int(p) < len(nodes)]
        return [int(nodes[p]["index"]) for p in pos], df.loc[pos, metric].to_numpy(float)

    idx_a, val_a = atlas_idx(df_a, nodes_a)
    idx_b, val_b = atlas_idx(df_b, nodes_b)
    common, a, b = align_vectors(val_a, idx_a, val_b, idx_b)
    if len(common) < 3:
        return _err(kind, f"only {len(common)} regions in common")

    ga, gb = na.get("global_metrics") or {}, nb.get("global_metrics") or {}
    global_rows = []
    for key in ga:
        va, vb = ga.get(key), gb.get(key)
        if isinstance(va, (bool, np.bool_)) or isinstance(vb, (bool, np.bool_)):
            global_rows.append({"metric": key, "a": str(va), "b": str(vb), "diff": None})
            continue
        try:
            fa, fb = float(va), float(vb)
        except (TypeError, ValueError):
            continue
        global_rows.append({"metric": key, "a": fa, "b": fb, "diff": fb - fa})

    return clean({
        "kind": kind,
        "label_a": ra.label,
        "label_b": rb.label,
        "filter": fname,
        "metric": metric,
        "metrics": metrics,
        "n": int(len(common)),
        **_node_payload(common, by_index),
        "a": a,
        "b": b,
        "diff": b - a,
        "stats": vector_difference_stats(a, b),
        "global": global_rows,
    })


def render_matrix_change_brain(
    dataset_a: str, label_a: str, dataset_b: str, label_b: str,
    *, source: str = "correlation", filter_name: str | None = None, signed: bool = True,
) -> str:
    """Glass brain of the per-region connectivity change (Schaefer-100 only)."""
    from ..glassbrain import _error_page, scalar_filled_html

    spec = compare_matrices_spec(
        dataset_a, label_a, dataset_b, label_b, source=source, filter_name=filter_name
    )
    if spec.get("error"):
        return _error_page(spec["error"])
    if not spec.get("brain_available"):
        return _error_page("Brain reprojection needs both results on the Schaefer-100 atlas.")
    key = "roi_shift" if signed else "roi_change"
    values = {
        int(i): float(v)
        for i, v in zip(spec["atlas_index"], spec[key])
        if v is not None
    }
    if not values:
        return _error_page("No per-region change to display.")
    vmax = max(abs(v) for v in values.values()) or 1.0
    title = "mean (B − A) per region" if signed else "mean |B − A| per region"
    return scalar_filled_html(values, symmetric=signed, vmax=vmax, title=title)
