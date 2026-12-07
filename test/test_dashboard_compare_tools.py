"""Compare-tab tools: side-by-side matrices and node metrics (A vs B)."""

from __future__ import annotations

import numpy as np
import pytest

from dashboard.backend import config
from dashboard.backend.serializers import compare_tools
from multifunbrain import PipelineConfig, run_pipeline

# surviving_labels() loads the Schaefer order file (gitignored data).
pytestmark = pytest.mark.skipif(
    not config.ATLAS_ORDER_FILE.exists(), reason="atlas order file unavailable"
)


def _blocks(seed: int, noise: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_per, k, n_t = 10, 3, 300
    latent = rng.normal(size=(k, n_t))
    x = np.empty((n_per * k, n_t))
    for b in range(k):
        x[b * n_per : (b + 1) * n_per] = latent[b] + noise * rng.normal(size=(n_per, n_t))
    return np.corrcoef(x)


@pytest.fixture(scope="module")
def results():
    a = run_pipeline(_blocks(0, 0.3), PipelineConfig(), label="global/test_bold")
    corr_b = _blocks(1, 0.6)
    corr_b[4, :] = corr_b[:, 4] = np.nan  # a dead region on B only → dropped
    b = run_pipeline(corr_b, PipelineConfig(), label="band/test_bold/s4")
    return {"A": a, "B": b}


@pytest.fixture
def patched(results, monkeypatch):
    monkeypatch.setattr(compare_tools, "_resolve", lambda ds, label: results.get(ds))
    return results


def _call(source="correlation", **kw):
    return compare_tools.compare_matrices_spec("A", "a", "B", "b", source=source, **kw)


def test_matrices_align_on_shared_regions(patched):
    spec = _call()
    assert "error" not in spec
    assert spec["n"] == 29 and spec["n_only_a"] == 1 and spec["n_only_b"] == 0
    assert 4 not in spec["atlas_index"]  # B's dead region is left out, not zero-filled
    a, b, d = (np.array(spec[k], dtype=float) for k in ("a", "b", "diff"))
    assert a.shape == b.shape == d.shape == (29, 29)
    assert np.allclose(d, b - a)
    assert spec["signed"] is True and spec["zmin"] == -spec["zmax"]
    assert spec["stats"]["n_pairs"] == 29 * 28 // 2
    assert len(spec["roi_change"]) == 29
    shift = np.array(spec["roi_shift"], dtype=float)
    expected = np.nanmean(np.where(np.eye(29, dtype=bool), np.nan, b - a), axis=1)
    assert np.allclose(shift, expected)
    assert spec["brain_available"] is False  # 30 synthetic regions, not Schaefer-100


def test_matrices_network_source_keeps_missing_nodes_nan(patched):
    spec = _call("network")
    assert "error" not in spec
    assert spec["filter"] in patched["A"].network_analyses
    a = np.array(spec["a"], dtype=float)
    assert np.all(a[np.isfinite(a)] >= 0) and spec["zmin"] == 0.0


def test_matrices_network_order_groups_regions(patched):
    spec = _call(order="network")
    groups = spec["groups"]
    # grouped order: each group occupies one contiguous run
    runs = [g for i, g in enumerate(groups) if i == 0 or g != groups[i - 1]]
    assert len(runs) == len(set(groups))


def test_matrices_unknown_selection(patched):
    spec = compare_tools.compare_matrices_spec("A", "a", "nope", "b")
    assert spec["error"] == "unknown result selection"


def test_nodes_spec(patched):
    # partial_correlation keeps every region in these synthetic blocks (the
    # absolute filter keeps only one block's giant component, different per side).
    spec = compare_tools.compare_nodes_spec(
        "A", "a", "B", "b", filter_name="partial_correlation", metric="not-a-metric"
    )
    assert "error" not in spec
    assert spec["filter"] == "partial_correlation"
    assert spec["metric"] == "strength"  # unknown metric falls back
    assert "clustering" in spec["metrics"]
    assert len(spec["a"]) == len(spec["b"]) == spec["n"]
    assert np.allclose(np.array(spec["diff"]), np.array(spec["b"]) - np.array(spec["a"]))
    rows = {r["metric"]: r for r in spec["global"]}
    assert "density" in rows and rows["density"]["diff"] == pytest.approx(
        rows["density"]["b"] - rows["density"]["a"]
    )


def test_nodes_spec_reports_disjoint_networks(patched):
    a_nodes = set(patched["A"].network_analyses["absolute"]["node_metrics"].index)
    b_nodes = set(patched["B"].network_analyses["absolute"]["node_metrics"].index)
    spec = compare_tools.compare_nodes_spec("A", "a", "B", "b", filter_name="absolute")
    if len(a_nodes & b_nodes) < 3:
        assert "regions in common" in spec["error"]
    else:
        assert "error" not in spec
