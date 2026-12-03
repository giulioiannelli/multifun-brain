"""Tests for the display backbone + 2-D layouts (``analysis/network/layout.py``)
and the dashboard ``network_spec`` serializer that uses them."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from dashboard.backend import config
from multifunbrain import PipelineConfig, run_pipeline
from multifunbrain.analysis.network import (
    anatomical_layout,
    backbone_layout,
    display_backbone,
    grouped_ring_layout,
)


def _dense(n: int = 30, seed: int = 0) -> nx.Graph:
    rng = np.random.default_rng(seed)
    g = nx.Graph()
    for i in range(n):
        for j in range(i + 1, n):
            g.add_edge(i, j, weight=float(rng.uniform(0.1, 1.0)))
    return g


class TestDisplayBackbone:
    def test_connected_and_sparse(self):
        g = _dense()
        b = display_backbone(g, k=2)
        assert set(b.nodes()) == set(g.nodes())
        assert nx.is_connected(b)
        assert b.number_of_edges() <= (g.number_of_nodes() - 1) + 2 * g.number_of_nodes()
        assert b.number_of_edges() < g.number_of_edges()

    def test_k0_is_maximum_spanning_tree(self):
        g = _dense()
        b = display_backbone(g, k=0)
        mst = nx.maximum_spanning_tree(g, weight="weight")
        assert b.number_of_edges() == g.number_of_nodes() - 1
        assert b.size(weight="weight") == pytest.approx(mst.size(weight="weight"))

    def test_keeps_each_nodes_strongest_edge_and_signs(self):
        g = nx.Graph()
        g.add_edge(0, 1, weight=-0.9)
        g.add_edge(0, 2, weight=0.2)
        g.add_edge(1, 2, weight=0.1)
        g.add_edge(2, 3, weight=0.5)
        g.add_node(4)  # isolated node stays, isolated
        b = display_backbone(g, k=1)
        assert b.has_edge(0, 1) and b[0][1]["weight"] == -0.9
        assert b.has_edge(2, 3)
        assert 4 in b and b.degree(4) == 0

    def test_negative_k_rejected(self):
        with pytest.raises(ValueError):
            display_backbone(_dense(5), k=-1)


class TestLayouts:
    @pytest.mark.parametrize("method", ["kamada", "spring", "grouped"])
    def test_backbone_layout_covers_nodes(self, method):
        g = display_backbone(_dense(), k=2)
        g.add_node(99)  # isolated component is tiled, not dropped
        groups = {n: n % 3 for n in g.nodes()}
        pos = backbone_layout(g, method=method, groups=groups)
        assert set(pos) == set(g.nodes())
        xy = np.array([pos[n] for n in g.nodes() if n != 99])
        assert np.isfinite(xy).all()
        assert np.abs(xy).max() == pytest.approx(1.0)
        # isolated node sits below the main component
        assert pos[99][1] < -1.0

    def test_backbone_layout_declutters(self):
        g = display_backbone(_dense(40), k=2)
        pos = backbone_layout(g, method="spring", min_dist=0.05)
        xy = np.array(list(pos.values()))
        d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        assert d.min() > 0.02

    def test_backbone_layout_bad_method(self):
        with pytest.raises(ValueError):
            backbone_layout(_dense(5), method="nope")

    def test_anatomical_layout_axes(self):
        coords = np.array([[-50.0, 0, 0], [50.0, 0, 0], [0, 60.0, 10.0], [0, -80.0, -10.0]])
        ax = anatomical_layout(coords, "axial")
        assert ax[0, 0] < ax[1, 0]  # left hemisphere drawn on the left
        assert ax[2, 1] > ax[3, 1]  # anterior drawn on top
        sag = anatomical_layout(coords, "sagittal")
        assert sag[2, 0] > sag[3, 0]  # anterior to the right
        cor = anatomical_layout(coords, "coronal")
        assert cor[2, 1] > cor[3, 1]  # superior on top
        assert np.abs(ax).max() == pytest.approx(1.0)
        with pytest.raises(ValueError):
            anatomical_layout(coords, "oblique")
        with pytest.raises(ValueError):
            anatomical_layout(coords[:, :2], "axial")

    def test_grouped_ring_contiguous(self):
        groups = ["a", "b", "a", "c", "b", "a"]
        xy = grouped_ring_layout(groups)
        assert np.allclose(np.hypot(xy[:, 0], xy[:, 1]), 1.0)
        ang = np.mod(np.pi / 2 - np.arctan2(xy[:, 1], xy[:, 0]), 2 * np.pi)
        order = [groups[i] for i in np.argsort(ang)]
        assert order == ["a", "a", "a", "b", "b", "c"]
        assert grouped_ring_layout([]).shape == (0, 2)


@pytest.fixture(scope="module")
def result():
    rng = np.random.default_rng(1)
    n_per, k, n_t = 10, 3, 200
    latent = rng.normal(size=(k, n_t))
    x = np.empty((n_per * k, n_t))
    for b in range(k):
        x[b * n_per : (b + 1) * n_per] = latent[b] + 0.4 * rng.normal(size=(n_per, n_t))
    return run_pipeline(np.corrcoef(x), PipelineConfig(), label="global/test_bold")


_needs_atlas = pytest.mark.skipif(
    not config.ATLAS_ORDER_FILE.exists(), reason="atlas order file unavailable"
)


@_needs_atlas
class TestNetworkSpec:
    def test_backbone_default(self, result):
        from dashboard.backend.serializers.network import network_spec

        spec = network_spec(result)
        assert "error" not in spec
        assert spec["display"] == "backbone"
        assert spec["n_edges_shown"] <= spec["n_edges_total"]
        assert spec["n_components_shown"] == 1
        ids = {n["id"] for n in spec["nodes"]}
        assert all(e["source"] in ids and e["target"] in ids for e in spec["edges"])
        for name in ("kamada", "spring", "grouped", "ring"):
            assert len(spec["layouts"][name]) == spec["n_nodes"]
        assert spec["default_layout"] == "kamada"
        assert set(spec["hubs"]) <= ids
        assert sum(g["n"] for g in spec["groups"]) == spec["n_nodes"]

    def test_display_modes(self, result):
        from dashboard.backend.serializers.network import network_spec

        full = network_spec(result, display="all")
        assert full["n_edges_shown"] == full["n_edges_total"]
        q = network_spec(result, display="quantile", edge_quantile=0.9)
        assert q["n_edges_shown"] <= max(1, int(0.11 * q["n_edges_total"]) + 1)
        t = network_spec(result, display="backbone", display_k=0)
        assert t["n_edges_shown"] == t["n_nodes"] - t["n_components_shown"]
        # metrics refer to the analysed graph, not the drawn one
        deg_full = {n["id"]: n["degree"] for n in full["nodes"]}
        assert all(n["degree"] == deg_full[n["id"]] for n in t["nodes"])
        assert network_spec(result, display="bogus")["display"] == "backbone"
