# 2026-12-03 — Network tab: readable 2-D network (branch `network-tab-viz`)

## Problem
The Network-tab graph was an unreadable ball ("pallocchio"). Root cause, measured
on `schaefer100_april2026/global/co2_MIRNoise_bold` (filter `absolute`):

- the stored percolation-threshold network keeps 4297 / 4753 edges (90% dense;
  the percolation threshold must keep the weakest node connected);
- the server spring layout ran on that near-complete graph → every node is
  equidistant → a uniform ball; a few weakly connected nodes were flung out and
  `fit` zoomed out to include them, shrinking the ball further;
- edge thinning (top-10% |w|) happened *after* layout, concentrated on a few hubs
  and left ~18 nodes isolated; drawn weights spanned 0.9915–0.998, so the
  linear light→dark edge ramp rendered nearly white under 30-px nodes;
- node size = strength / max-strength: on a dense graph every node is ~max.

## Change
- `multifunbrain/analysis/network/layout.py` (new): `display_backbone`
  (maximum spanning forest of |w| ∪ top-k per node), `backbone_layout`
  (Kamada-Kawai / spring / spring with intra-group pull, components packed,
  overlap relaxation), `anatomical_layout` (axial / sagittal / coronal MNI
  projections), `grouped_ring_layout`.
- `dashboard/backend/serializers/network.py::network_spec`: new `display`
  (`backbone` default, `quantile`, `all`) + `display_k` params (forwarded by
  `routes/plots.py`); layouts computed on the drawn graph; nodes carry group,
  colour, compact label, degree/strength of the analysed graph; spec carries
  `groups` legend, `hubs`, `default_layout`.
- `dashboard/backend/atlas.py`: `display_group` — canonical Yeo-7 names/colours
  for Schaefer; approximate gross lobe (keyword map) for HarvardOxford-48, which
  previously rendered all grey.
- `NetworkGraph.tsx`: legend side panel (groups clickable → highlight, size
  scale, edge colour bar), hover tooltip, click → neighbourhood highlight +
  strongest-links list, hub labels de-overlapped greedily, ring labels outside
  the circle, orientation marks on anatomical views, Fit / high-res PNG export.
  Edge width/shade/opacity by |w| percentile rank (default). Still used by the
  LRG tab (layout `lrg`, community colours) unchanged in behaviour.
- `ExploreView.tsx`: controls "Drawn edges", new layout list, "Labels".

## Not changed
No analysis result is altered: the display backbone only selects which stored
edges are drawn. NaN/dead-region handling and the node-identity invariant are
untouched (node ids stay survivor positions; coords via `surviving_coords`).

## Open
- The LRG tab's clustered network (MDS of the diffusion distance) still draws
  the full stored graph and can collapse to a ball at the default τ; the same
  `display_backbone` could thin its *drawn* edges.
- `partial_correlation` on the April global averages yields a 2-node graph —
  a pipeline/data question, not a display one.
