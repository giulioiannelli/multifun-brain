"""Serializers for Section-3 (standard network) plots, per filter method.

Filter selection is tolerant: an unknown/absent ``filter_name`` falls back to the
first available filter. The 2-D network graph draws a display-only thinning of
the analysed graph (a spanning backbone by default) with server-side layouts
(backbone force layouts, anatomical projections, a ring grouped by atlas
network); the frontend (Cytoscape) renders the preset positions.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from multifunbrain.analysis.network.layout import (
    anatomical_layout,
    backbone_layout,
    display_backbone,
    grouped_ring_layout,
)

from ..atlas import HO_LOBE_COLORS, YEO7_GROUPS, display_group
from ..encode import clean
from ..graphs import derive_graph, result_gamma
from ..remap import surviving_coords, surviving_labels


def resolve_filter(result, filter_name: str | None) -> str | None:
    """Pick *filter_name* if present, else the first available network filter."""
    filters = list(result.network_analyses.keys())
    if not filters:
        return None
    if filter_name in filters:
        return filter_name
    return filters[0]


def global_metrics_spec(result, *, filter_name: str | None = None, **_) -> dict:
    fname = resolve_filter(result, filter_name)
    if fname is None:
        return {"kind": "global_metrics", "label": result.label, "error": "no network analyses"}
    gm = result.network_analyses[fname].get("global_metrics", {})
    return clean(
        {"kind": "global_metrics", "label": result.label, "filter": fname, "metrics": gm}
    )


def degree_distribution_spec(result, *, filter_name: str | None = None, **_) -> dict:
    fname = resolve_filter(result, filter_name)
    if fname is None:
        return {"kind": "degree_distribution", "label": result.label, "error": "no network analyses"}
    dd = result.network_analyses[fname].get("degree_distribution", {})
    hist = dd.get("histogram")
    counts, edges = (hist[0], hist[1]) if hist is not None else (None, None)
    return clean(
        {
            "kind": "degree_distribution",
            "label": result.label,
            "filter": fname,
            "counts": counts,
            "edges": edges,
            "values": dd.get("values"),
            "mean": dd.get("mean"),
            "std": dd.get("std"),
            "min": dd.get("min"),
            "max": dd.get("max"),
        }
    )


def node_metrics_spec(result, *, filter_name: str | None = None, **_) -> dict:
    fname = resolve_filter(result, filter_name)
    if fname is None:
        return {"kind": "node_metrics", "label": result.label, "error": "no network analyses"}
    df = result.network_analyses[fname].get("node_metrics")
    if df is None:
        return {"kind": "node_metrics", "label": result.label, "filter": fname, "error": "no node metrics"}
    nodes = surviving_labels(result)
    names = []
    for idx in df.index:
        i = int(idx)
        names.append(nodes[i]["short"] if 0 <= i < len(nodes) else f"node-{i}")
    return clean(
        {
            "kind": "node_metrics",
            "label": result.label,
            "filter": fname,
            "columns": list(df.columns),
            "names": names,
            "rows": df.to_numpy(),
        }
    )


DISPLAY_MODES = ("backbone", "quantile", "all")

# Canvas half-width for preset positions (Cytoscape fits the view anyway; this
# only fixes the ratio between node size and inter-node distance).
_CANVAS = 450.0


def _display_graph(graph: nx.Graph, display: str, k: int, edge_quantile: float) -> nx.Graph:
    """The subgraph that is *drawn*. Never used for any metric."""
    if display == "all":
        return graph
    if display == "quantile":
        w = np.abs([d.get("weight", 1.0) for _, _, d in graph.edges(data=True)])
        thresh = float(np.quantile(w, edge_quantile)) if w.size else 0.0
        sub = nx.Graph()
        sub.add_nodes_from(graph.nodes(data=True))
        sub.add_edges_from(
            (u, v, d) for u, v, d in graph.edges(data=True) if abs(d.get("weight", 1.0)) >= thresh
        )
        return sub
    return display_backbone(graph, k=max(0, int(k)))


_ABBREV = (
    ("anterior division", "ant."), ("posterior division", "post."),
    ("superior division", "sup."), ("inferior division", "inf."),
    ("temporooccipital part", "TO"), ("pars triangularis", "tri."),
    ("pars opercularis", "oper."), (" (formerly Supplementary Motor Cortex)", ""),
    (" (includes H1 and H2)", ""), ("Gyrus", "G."), ("Cortex", "C."),
)


def _short_label(meta: dict) -> str:
    """Compact on-canvas label: ``LH_Default_pCunPCC_2`` → ``L Default pCunPCC 2``."""
    name = meta.get("short") or meta.get("name") or ""
    if name.startswith(("LH_", "RH_")):
        return name[0] + " " + name[3:].replace("_", " ")
    for full, abbr in _ABBREV:
        name = name.replace(full, abbr)
    return name.replace(", ", " ")


def _screen(xy) -> list[list[float]]:
    """Unit-box math coordinates → Cytoscape screen coordinates (y down)."""
    return [[float(x) * _CANVAS, -float(y) * _CANVAS] for x, y in xy]


def _layouts(
    shown: nx.Graph, node_ids: list, groups: dict, coords: np.ndarray | None, ring_key: list
) -> dict[str, list]:
    """Named 2-D layouts of the drawn graph, positions aligned to *node_ids*.

    Any layout that fails is omitted rather than failing the whole spec.
    """
    out: dict[str, list] = {}
    for method in ("kamada", "spring", "grouped"):
        try:
            pos = backbone_layout(shown, method=method, groups=groups)
            out[method] = _screen([pos[n] for n in node_ids])
        except Exception:  # noqa: BLE001 - a failed layout is just dropped
            continue
    if coords is not None:
        for view in ("axial", "sagittal", "coronal"):
            out[view] = _screen(anatomical_layout(coords, view))
    out["ring"] = _screen(grouped_ring_layout([groups[n] for n in node_ids], ring_key))
    return out


def network_spec(
    result,
    *,
    filter_name: str | None = None,
    display: str = "backbone",
    display_k: int = 2,
    edge_quantile: float = 0.9,
    sparsify: str | None = None,
    sparsify_alpha: float = 0.05,
    sparsify_threshold: float = 0.3,
    **_,
) -> dict:
    """Cytoscape spec for the 2-D network: drawn edges, node encodings, layouts.

    ``sparsify`` picks the graph to analyse (see :func:`graphs.derive_graph`);
    ``display`` only thins what is *drawn*: ``backbone`` = maximum spanning
    forest of |w| plus each node's ``display_k`` strongest links (connected,
    no isolated nodes), ``quantile`` = edges with |w| above the ``edge_quantile``
    quantile, ``all`` = every edge. Node degree / strength always refer to the
    analysed graph, not the drawn one. Layouts are computed on the drawn graph,
    plus anatomical projections of the atlas centroids when available.
    """
    fname = resolve_filter(result, filter_name)
    if fname is None or fname not in result.filtered_networks:
        return {"kind": "network", "label": result.label, "error": "no filtered network"}
    if display not in DISPLAY_MODES:
        display = "backbone"
    graph, eff_sparsify = derive_graph(
        result, fname, sparsify, sparsify_alpha, sparsify_threshold
    )
    shown = _display_graph(graph, display, display_k, edge_quantile)
    nodes_meta = surviving_labels(result)
    node_ids = list(graph.nodes())

    try:
        coords = surviving_coords(result)
    except Exception:  # noqa: BLE001 - no centroids just means no anatomical layouts
        coords = np.empty((0, 3))
    has_coords = coords.shape[0] == len(nodes_meta) and bool(np.isfinite(coords).all())

    strength = dict(graph.degree(weight="weight"))
    degree = dict(graph.degree())
    shown_degree = dict(shown.degree())

    groups: dict = {}
    legend: dict[str, dict] = {}
    nodes = []
    node_coords = []
    for nid in node_ids:
        idx = int(nid)
        meta = nodes_meta[idx] if 0 <= idx < len(nodes_meta) else {
            "name": f"node-{idx}", "short": f"node-{idx}", "hemisphere": "?",
            "network": "?", "color": "#888888",
        }
        gname, gcolor = display_group(meta)
        groups[nid] = gname
        entry = legend.setdefault(gname, {"name": gname, "color": gcolor, "n": 0})
        entry["n"] += 1
        node_coords.append(coords[idx] if has_coords and 0 <= idx < len(coords) else None)
        nodes.append(
            {
                "id": str(idx),
                "name": meta["short"],
                "label": _short_label(meta),
                "full_name": meta["name"],
                "hemisphere": meta.get("hemisphere", "?"),
                "network": meta.get("network", "?"),
                "group": gname,
                "color": gcolor,
                "degree": int(degree.get(nid, 0)),
                "strength": float(strength.get(nid, 0.0)),
                "shown_degree": int(shown_degree.get(nid, 0)),
            }
        )

    xyz = np.array(node_coords, dtype=float) if has_coords and node_ids else None
    # Ring order inside a group: left before right hemisphere, then front to back.
    ring_key = [
        ((0 if n["hemisphere"] == "LH" else 1), -(xyz[i][1] if xyz is not None else -i))
        for i, n in enumerate(nodes)
    ]
    layouts = _layouts(shown, node_ids, groups, xyz, ring_key)
    default_layout = "kamada" if "kamada" in layouts else next(iter(layouts), None)
    if default_layout:
        for n, (x, y) in zip(nodes, layouts[default_layout]):
            n["x"], n["y"] = x, y

    # Hubs (by |strength| in the analysed graph) get a permanent label.
    n_hubs = min(len(nodes), max(4, round(len(nodes) / 12)))
    hubs = [n["id"] for n in sorted(nodes, key=lambda n: -abs(n["strength"]))[:n_hubs]]

    edges = []
    for u, v, d in shown.edges(data=True):
        edges.append(
            {
                "source": str(int(u)),
                "target": str(int(v)),
                "weight": float(d.get("weight", 1.0)),
                "intra": groups.get(u) == groups.get(v),
            }
        )
    sw = np.array([e["weight"] for e in edges], dtype=float)
    aw = np.abs(sw)

    return clean(
        {
            "kind": "network",
            "label": result.label,
            "filter": fname,
            "sparsify": eff_sparsify,
            "display": display,
            "display_k": int(display_k),
            "edge_quantile": edge_quantile,
            "gamma_available": result_gamma(result) is not None,
            "nodes": nodes,
            "edges": edges,
            "layouts": layouts,
            "default_layout": default_layout,
            "groups": list(legend.values()),
            "group_title": (
                "Yeo-7 network" if any(n["network"] in YEO7_GROUPS for n in nodes)
                else "Lobe (approx.)" if any(g in HO_LOBE_COLORS for g in legend)
                else "Region group"
            ),
            "hubs": hubs,
            "n_nodes": len(nodes),
            "n_edges_total": graph.number_of_edges(),
            "n_edges_shown": len(edges),
            "n_components_shown": nx.number_connected_components(shown) if node_ids else 0,
            "w_min": float(sw.min()) if sw.size else 0.0,
            "w_max": float(sw.max()) if sw.size else 0.0,
            "w_absmax": float(aw.max()) if aw.size else 0.0,
            "w_absmin": float(aw.min()) if aw.size else 0.0,
            "has_negative": bool((sw < 0).any()) if sw.size else False,
        }
    )
