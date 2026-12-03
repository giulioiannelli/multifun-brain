"""Display-oriented graph thinning and 2-D layouts for brain networks.

Correlation backbones are often close to complete (a percolation threshold keeps
every node connected, which on a strongly correlated dataset keeps most edges).
Drawn as-is, any force layout of such a graph is a uniform ball. The helpers
here produce a *drawing* of the graph, never a new analysis object:

- :func:`display_backbone` keeps the maximum spanning forest of ``|w|`` plus each
  node's ``k`` strongest links — connected, sparse, and faithful to the
  strongest couplings.
- :func:`backbone_layout` lays out such a sparse graph (Kamada-Kawai, spring, or
  spring with an extra pull between nodes of the same group), packing connected
  components side by side so isolated nodes don't shrink the main component.
- :func:`anatomical_layout` projects MNI centroids onto an axial, sagittal or
  coronal plane.
- :func:`grouped_ring_layout` places nodes on a circle, contiguous by group.

All positions are returned in "math" orientation (``y`` grows upwards) and
normalised to roughly ``[-1, 1]``.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence

import networkx as nx
import numpy as np

__all__ = [
    "anatomical_layout",
    "backbone_layout",
    "display_backbone",
    "grouped_ring_layout",
]

BACKBONE_LAYOUTS = ("kamada", "spring", "grouped")
ANATOMICAL_VIEWS = ("axial", "sagittal", "coronal")


def display_backbone(graph: nx.Graph, k: int = 2, *, weight: str = "weight") -> nx.Graph:
    """Maximum spanning forest of ``|weight|`` united with each node's top-``k`` edges.

    Every node of *graph* is kept (isolated nodes stay isolated), and every
    connected component of *graph* stays connected. Edge attributes are copied
    unchanged, so signed weights keep their sign. ``k=0`` gives the spanning
    forest alone.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    absg = nx.Graph()
    absg.add_nodes_from(graph.nodes())
    for u, v, d in graph.edges(data=True):
        absg.add_edge(u, v, _absw=abs(float(d.get(weight, 1.0))))

    keep: set[frozenset] = set()
    for u, v in nx.maximum_spanning_edges(absg, weight="_absw", data=False):
        keep.add(frozenset((u, v)))
    if k > 0:
        for n in absg.nodes():
            nbrs = sorted(absg[n].items(), key=lambda kv: -kv[1]["_absw"])[:k]
            for m, _ in nbrs:
                keep.add(frozenset((n, m)))

    out = nx.Graph()
    out.add_nodes_from(graph.nodes(data=True))
    for u, v, d in graph.edges(data=True):
        if frozenset((u, v)) in keep:
            out.add_edge(u, v, **d)
    return out


def _normalise(xy: np.ndarray) -> np.ndarray:
    """Centre and scale *xy* so the largest coordinate magnitude is 1."""
    if xy.size == 0:
        return xy
    xy = xy - xy.mean(axis=0)
    span = float(np.abs(xy).max())
    return xy / span if span > 0 else xy


def _declutter(xy: np.ndarray, min_dist: float, iters: int = 80, seed: int = 0) -> np.ndarray:
    """Push apart points closer than *min_dist* (simple pairwise relaxation)."""
    xy = xy.copy()
    n = len(xy)
    if n < 2 or min_dist <= 0:
        return xy
    rng = np.random.default_rng(seed)
    for _ in range(iters):
        diff = xy[:, None, :] - xy[None, :, :]
        dist = np.sqrt((diff**2).sum(-1))
        np.fill_diagonal(dist, np.inf)
        close = dist < min_dist
        if not close.any():
            break
        zero = dist == 0
        if zero.any():
            jitter = rng.normal(scale=min_dist * 1e-2, size=diff.shape)
            diff = np.where(zero[..., None], jitter, diff)
            dist = np.where(zero, np.sqrt((diff**2).sum(-1)), dist)
        push = np.where(close, (min_dist - dist) / (2 * dist), 0.0)
        xy += (diff * push[..., None]).sum(axis=1)
    return xy


def _component_layout(
    sub: nx.Graph,
    method: str,
    groups: Mapping[Hashable, Hashable] | None,
    group_pull: float,
    seed: int,
    min_dist: float = 0.0,
) -> np.ndarray:
    nodes = list(sub.nodes())
    n = len(nodes)
    if n == 1:
        return np.zeros((1, 2))
    if n == 2:
        return np.array([[-0.5, 0.0], [0.5, 0.0]])
    if method == "kamada":
        pos = nx.kamada_kawai_layout(sub, weight=None)
    else:
        g = nx.Graph()
        g.add_nodes_from(nodes)
        # Rank-normalised attraction: strong links pull harder, but a narrow
        # weight distribution can't collapse every spring to the same length.
        ws = np.array([abs(float(d.get("weight", 1.0))) for _, _, d in sub.edges(data=True)])
        order = np.argsort(np.argsort(ws)) if ws.size else ws
        denom = max(1, ws.size - 1)
        for (u, v), r in zip(sub.edges(), order):
            g.add_edge(u, v, a=0.3 + float(r) / denom)
        if method == "grouped" and groups is not None:
            for i, a in enumerate(nodes):
                for b in nodes[i + 1 :]:
                    if groups.get(a) == groups.get(b) and not g.has_edge(a, b):
                        g.add_edge(a, b, a=group_pull)
        pos = nx.spring_layout(g, weight="a", seed=seed, iterations=300)
    xy = _normalise(np.array([pos[v] for v in nodes], dtype=float))
    return _normalise(_declutter(xy, min_dist, seed=seed))


def backbone_layout(
    graph: nx.Graph,
    *,
    method: str = "kamada",
    groups: Mapping[Hashable, Hashable] | None = None,
    group_pull: float = 0.08,
    seed: int = 42,
    min_dist: float = 0.05,
) -> dict[Hashable, tuple[float, float]]:
    """2-D positions for a sparse (display) graph.

    ``method`` is ``"kamada"`` (Kamada-Kawai on hop distance — even spacing,
    deterministic), ``"spring"`` (Fruchterman-Reingold with rank-normalised
    attraction) or ``"grouped"`` (spring plus a weak pull ``group_pull`` between
    nodes sharing a value in *groups*, e.g. an atlas network). Connected
    components are laid out separately: the largest sits in the unit box, the
    rest are tiled in a strip underneath, scaled by their size. Within the
    largest component, nodes closer than ``min_dist`` (in the unit box) are pushed
    apart so markers don't sit on top of each other.
    """
    if method not in BACKBONE_LAYOUTS:
        raise ValueError(f"method must be one of {BACKBONE_LAYOUTS}")
    comps = sorted(nx.connected_components(graph), key=lambda c: (-len(c), min(map(str, c))))
    if not comps:
        return {}
    pos: dict[Hashable, tuple[float, float]] = {}
    main = graph.subgraph(comps[0])
    xy = _component_layout(main, method, groups, group_pull, seed, min_dist)
    for v, (x, y) in zip(main.nodes(), xy):
        pos[v] = (float(x), float(y))
    rest = comps[1:]
    if rest:
        n_main = len(comps[0])
        # Small components: size proportional to sqrt(n) relative to the main one.
        cell = 2.0 / max(4, int(np.ceil(np.sqrt(len(rest)))) * 2)
        per_row = max(1, int(2.0 / cell))
        for i, comp in enumerate(rest):
            sub = graph.subgraph(comp)
            cxy = _component_layout(sub, method, groups, group_pull, seed)
            scale = 0.45 * cell * min(1.0, np.sqrt(len(comp) / max(1, n_main)) * 4)
            row, col = divmod(i, per_row)
            cx = -1.0 + cell * (col + 0.5)
            cy = -1.0 - cell * (row + 0.8)
            for v, (x, y) in zip(sub.nodes(), cxy):
                pos[v] = (float(cx + scale * x), float(cy + scale * y))
    return pos


def anatomical_layout(coords: np.ndarray, view: str = "axial") -> np.ndarray:
    """Project ``(n, 3)`` MNI coordinates onto a 2-D plane.

    ``axial``: x = left→right, y = posterior→anterior (seen from above, left
    hemisphere on the left). ``sagittal``: x = posterior→anterior, y =
    inferior→superior (seen from the left). ``coronal``: x = left→right, y =
    inferior→superior (seen from behind). Positions are centred and scaled to
    ``[-1, 1]`` with a common factor, so anatomical proportions are preserved.
    """
    c = np.asarray(coords, dtype=float)
    if c.ndim != 2 or c.shape[1] != 3:
        raise ValueError("coords must have shape (n, 3)")
    if view == "axial":
        xy = c[:, [0, 1]]
    elif view == "sagittal":
        xy = c[:, [1, 2]]
    elif view == "coronal":
        xy = c[:, [0, 2]]
    else:
        raise ValueError(f"view must be one of {ANATOMICAL_VIEWS}")
    return _normalise(xy)


def grouped_ring_layout(
    groups: Sequence[Hashable], order: Sequence[float] | None = None, gap: float = 1.5
) -> np.ndarray:
    """Positions on the unit circle, with each group occupying a contiguous arc.

    Groups appear in order of first occurrence in *groups*; within a group nodes
    are sorted by *order* (e.g. hemisphere then anterior-posterior position).
    ``gap`` is the empty space between consecutive groups, in node slots.
    """
    n = len(groups)
    if n == 0:
        return np.zeros((0, 2))
    keys = list(order) if order is not None else list(range(n))
    seen: dict[Hashable, int] = {}
    for g in groups:
        seen.setdefault(g, len(seen))
    idx = sorted(range(n), key=lambda i: (seen[groups[i]], keys[i]))
    n_groups = len(seen)
    total = n + (gap * n_groups if n_groups > 1 else 0.0)
    out = np.zeros((n, 2))
    slot = 0.0
    prev = None
    for i in idx:
        if prev is not None and groups[i] != prev and n_groups > 1:
            slot += gap
        theta = np.pi / 2 - 2 * np.pi * slot / total
        out[i] = (np.cos(theta), np.sin(theta))
        slot += 1.0
        prev = groups[i]
    return out
