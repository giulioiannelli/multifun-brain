"""Schaefer-2018 atlas parsing + parcel centroids.

Reads the ``*_order.txt`` file (``index  name  R  G  B  0`` per parcel) into
:class:`Region` records used to label heatmap/network/3-D nodes. Parcel centroid
MNI coordinates (for the 3-D brain) are derived once from the parcellation NIfTI
via nilearn and cached to disk.

Atlas note: the data-layout guide mentions "17 networks" but only the
7-network order file ships in the repo; we parse whatever file is configured and
expose its actual network labels.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config


@dataclass(frozen=True)
class Region:
    """One atlas parcel."""

    index: int  # 0-based parcel index (matches matrix row order before dropping)
    name: str  # raw, e.g. "7Networks_LH_Vis_1"
    short: str  # without the leading "NNetworks_", e.g. "LH_Vis_1"
    hemisphere: str  # "LH" | "RH"
    network: str  # "Vis", "SomMot", ...
    color: str  # "#rrggbb"


@lru_cache(maxsize=4)
def load_atlas(order_file: str | None = None) -> tuple[Region, ...]:
    """Parse the Schaefer order file into a tuple of :class:`Region` (0-indexed)."""
    path = Path(order_file) if order_file else config.ATLAS_ORDER_FILE
    regions: list[Region] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        idx = int(parts[0]) - 1  # file is 1-based; matrices are 0-based
        name = parts[1]
        r, g, b = int(parts[2]), int(parts[3]), int(parts[4])
        toks = name.split("_")
        hemisphere = toks[1] if len(toks) > 1 else "?"
        network = toks[2] if len(toks) > 2 else "?"
        short = name.split("_", 1)[1] if "_" in name else name
        regions.append(
            Region(idx, name, short, hemisphere, network, f"#{r:02x}{g:02x}{b:02x}")
        )
    return tuple(regions)


def region_count() -> int:
    return len(load_atlas())


@lru_cache(maxsize=2)
def harvard_oxford_names(xml_file: str | None = None) -> tuple[str, ...]:
    """Region names (in 0-based index order) from the HarvardOxford-Cortical
    FSL atlas XML — the channel labels for the 48-parcel raw set.

    The XML is ``<label index="i" …>Name</label>`` per parcel; we return the
    names sorted by ``index``. Returns an empty tuple when the file is absent or
    unparseable (``data/`` is gitignored, so the XML ships with the collaborator
    data, not the repo), letting callers fall back to generic ``region-N``
    labels instead of failing.
    """
    path = Path(xml_file) if xml_file else config.HARVARD_OXFORD_XML
    if not path.exists():
        return ()
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return ()
    labels: list[tuple[int, str]] = []
    for label in root.findall(".//label"):
        idx = label.get("index")
        if idx is None:
            continue
        labels.append((int(idx), (label.text or "").strip()))
    labels.sort(key=lambda t: t[0])
    return tuple(name for _, name in labels)


@lru_cache(maxsize=1)
def parcel_centroids() -> np.ndarray:
    """(n_parcels, 3) MNI coordinates of parcel centroids, cached to disk.

    Imports nilearn lazily so the dashboard's non-3-D paths never pay for it.
    """
    cache = config.CACHE_DIR / "schaefer_centroids.npy"
    if cache.exists():
        return np.load(cache)
    from nilearn.plotting import find_parcellation_cut_coords

    coords = np.asarray(find_parcellation_cut_coords(str(config.ATLAS_NIFTI)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, coords)
    return coords


@lru_cache(maxsize=1)
def harvard_oxford_centroids() -> np.ndarray:
    """(48, 3) MNI centroids of the HarvardOxford cortical parcels, cached to disk.

    Row ``i`` is the centre-of-mass of atlas label ``i + 1`` (0-based to match the
    correlation-matrix row order), so identity is well-defined for the 3-D brain of
    the 48-parcel set — the same standard FSL cortical atlas whose names
    :func:`harvard_oxford_names` reads. The parcellation volume comes from nilearn's
    bundled HarvardOxford atlas (``cort-maxprob-thr25-2mm``), fetched once and then
    cached locally. Returns an empty ``(0, 3)`` array on any failure (atlas not
    downloadable offline, a label missing after thresholding), so callers fall back
    to the "centroids unavailable" message rather than misplacing nodes.
    """
    cache = config.CACHE_DIR / "harvardoxford_centroids.npy"
    if cache.exists():
        return np.load(cache)
    try:
        from nilearn import datasets

        ho = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
        img = ho["maps"]
        data = np.asarray(img.get_fdata()).astype(int)
        affine = img.affine
        n = 48
        coords = np.full((n, 3), np.nan)
        for label in range(1, n + 1):
            vox = np.argwhere(data == label)
            if vox.size == 0:
                continue
            center = np.append(vox.mean(axis=0), 1.0)
            coords[label - 1] = (affine @ center)[:3]
        if not np.isfinite(coords).all():
            return np.empty((0, 3))  # a parcel vanished at this threshold — bail safely
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, coords)
        return coords
    except Exception:  # noqa: BLE001 - offline / missing atlas must degrade, not crash
        return np.empty((0, 3))


# Display groups for 2-D network colouring. Schaefer parcels already carry a
# Yeo-7 network (with per-parcel colour jitter); map them to one canonical colour
# and a readable name. HarvardOxford parcels have no network: group them by gross
# lobe from the region name (approximate, for colouring only).
YEO7_GROUPS: dict[str, tuple[str, str]] = {
    "Vis": ("Visual", "#781286"),
    "SomMot": ("Somatomotor", "#4682b4"),
    "DorsAttn": ("Dorsal attention", "#00760e"),
    "SalVentAttn": ("Salience / ventral attention", "#c43afa"),
    "Limbic": ("Limbic", "#b8d97a"),
    "Cont": ("Frontoparietal control", "#e69422"),
    "Default": ("Default mode", "#cd3e4e"),
}

HO_LOBE_COLORS: dict[str, str] = {
    "Frontal": "#4477aa",
    "Parietal": "#228833",
    "Temporal": "#ccbb44",
    "Occipital": "#aa3377",
    "Cingulate / insula / MTL": "#ee7733",
}

_HO_LOBE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Cingulate / insula / MTL", ("Insular", "Cingulate", "Paracingulate", "Subcallosal", "Parahippocampal")),
    ("Temporal", ("Temporal", "Planum", "Heschl")),
    ("Occipital", ("Occipital", "calcarine", "Cuneal", "Lingual")),
    ("Parietal", ("Parietal", "Postcentral", "Supramarginal", "Angular", "Precuneous", "Central Opercular")),
    ("Frontal", ("Frontal", "Precentral", "Juxtapositional")),
)


def harvard_oxford_lobe(name: str) -> str | None:
    """Gross lobe of a HarvardOxford cortical region name, or ``None`` if unknown."""
    for lobe, keys in _HO_LOBE_KEYWORDS:
        if any(k in name for k in keys):
            return lobe
    return None


def display_group(node: dict) -> tuple[str, str]:
    """``(group name, colour)`` for a :func:`remap.surviving_labels` descriptor."""
    net = node.get("network", "?")
    if net in YEO7_GROUPS:
        return YEO7_GROUPS[net]
    if net and net != "?":
        return net, node.get("color", "#888888")
    lobe = harvard_oxford_lobe(node.get("name", ""))
    if lobe is not None:
        return lobe, HO_LOBE_COLORS[lobe]
    return "Unassigned", "#9e9e9e"
