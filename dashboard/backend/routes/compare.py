"""Comparison routes: the Compare tab's tools for two selections (A vs B).

``GET /api/compare`` returns JSON (Baker's gamma, cophenetic r, per-ROI shift,
observed-vs-null histogram data, top reorganised/stable). ``GET /api/compare/brain``
returns a standalone nilearn glass-brain page (per-ROI calibrated shift painted on
the parcellation) for an ``<iframe>``. ``GET /api/compare/matrices`` and
``GET /api/compare/nodes`` return the side-by-side matrix and node-metric
comparisons.
"""

from __future__ import annotations

from fastapi import APIRouter, Query
from fastapi.responses import HTMLResponse

from ..encode import clean
from ..serializers import compare as compare_mod
from ..serializers import compare_tools

router = APIRouter()


@router.get("/compare")
def compare(
    dataset_a: str,
    label_a: str,
    dataset_b: str,
    label_b: str,
    filter_a: str | None = Query(default=None),
    filter_b: str | None = Query(default=None),
    null_kind: str = Query(default="none"),
    n_surrogates: int = Query(default=60),
    backbone: str = Query(default="lans"),
) -> dict:
    """Compare two results' LRG hierarchies."""
    spec = compare_mod.compare_spec(
        dataset_a, label_a, filter_a, dataset_b, label_b, filter_b,
        null_kind=null_kind, n_surrogates=n_surrogates, backbone=backbone,
    )
    return clean(spec)


@router.get("/compare/brain", response_class=HTMLResponse)
def compare_brain(
    dataset_a: str,
    label_a: str,
    dataset_b: str,
    label_b: str,
    filter_a: str | None = Query(default=None),
    filter_b: str | None = Query(default=None),
    null_kind: str = Query(default="none"),
    n_surrogates: int = Query(default=60),
    backbone: str = Query(default="lans"),
) -> HTMLResponse:
    """Glass brain of the per-ROI comparison scalar (calibrated cophenetic shift)."""
    html = compare_mod.render_compare_brain(
        dataset_a, label_a, filter_a, dataset_b, label_b, filter_b,
        null_kind=null_kind, n_surrogates=n_surrogates, backbone=backbone,
    )
    return HTMLResponse(content=html)


@router.get("/compare/matrices")
def compare_matrices(
    dataset_a: str,
    label_a: str,
    dataset_b: str,
    label_b: str,
    source: str = Query(default="correlation"),
    filter: str | None = Query(default=None),
    order: str = Query(default="atlas"),
) -> dict:
    """Two results' matrices on their shared regions, plus ``B - A`` and statistics."""
    return compare_tools.compare_matrices_spec(
        dataset_a, label_a, dataset_b, label_b,
        source=source, filter_name=filter, order=order,
    )


@router.get("/compare/nodes")
def compare_nodes(
    dataset_a: str,
    label_a: str,
    dataset_b: str,
    label_b: str,
    filter: str | None = Query(default=None),
    metric: str = Query(default="strength"),
) -> dict:
    """One node metric per shared region for A and B, plus both global metrics."""
    return compare_tools.compare_nodes_spec(
        dataset_a, label_a, dataset_b, label_b, filter_name=filter, metric=metric,
    )


@router.get("/compare/matrices/brain", response_class=HTMLResponse)
def compare_matrices_brain(
    dataset_a: str,
    label_a: str,
    dataset_b: str,
    label_b: str,
    source: str = Query(default="correlation"),
    filter: str | None = Query(default=None),
    signed: bool = Query(default=True),
) -> HTMLResponse:
    """Glass brain of the per-region connectivity change between A and B."""
    html = compare_tools.render_matrix_change_brain(
        dataset_a, label_a, dataset_b, label_b,
        source=source, filter_name=filter, signed=signed,
    )
    return HTMLResponse(content=html)
