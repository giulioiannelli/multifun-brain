# 2026-12-07 — Compare tab becomes a toolbox

**Why.** The Compare tab only compared the two selections' LRG hierarchies
(Baker's γ, cophenetic shift). The user asked for several difference-checking
tools, first of all the two matrices side by side (e.g. two bands of the same
result) with a visualisation of their differences.

**What.**
- `multifunbrain/analysis/compare.py` (new, exported from `multifunbrain.analysis`):
  `common_indices`, `align_matrices`, `align_vectors` (alignment by original
  atlas index), `matrix_difference_stats` (edge r / ρ, mean / mean-|Δ| / RMS / max
  difference, relative Frobenius norm, sign-flip fraction — finite pairs only),
  `roi_matrix_change` (per-region mean |B − A| or signed mean B − A),
  `vector_difference_stats`.
- `dashboard/backend/serializers/compare_tools.py` + routes
  `/api/compare/matrices`, `/api/compare/matrices/brain`, `/api/compare/nodes`.
- Frontend: `CompareView` keeps one A/B selection (+ swap) and switches between
  tools in `components/compare/`:
  - **Matrices** — A and B heatmaps (same scale, shared zoom window, network
    colour strips), B − A (robust 99% or full range), edge scatter B vs A,
    weight / Δ distributions, most-changed regions, per-region change on the
    nilearn glass brain. Source: correlation, MP-cleaned, or filtered network.
  - **Node metrics** — metric per region (scatter vs identity, largest ±
    changes) and global metrics A / B / Δ.
  - **Hierarchy (LRG)** — the previous Compare content, unchanged.
- Tests: `test/test_analysis_compare.py`, `test/test_dashboard_compare_tools.py`.
