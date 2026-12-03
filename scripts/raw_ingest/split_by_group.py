"""Split one raw dataset into per-group raw datasets (e.g. AD / HC / MCI).

    python -m scripts.raw_ingest.split_by_group \
        --raw-root data/raw_data_schaefer100_newad2026 \
        --groups   data/raw_data_schaefer100_newad2026/utils/subjects.tsv

reads a subject table (``.tsv`` / ``.csv`` / ``.xlsx``; columns ``ID`` and
``group`` by default) and copies every timecourse of a subject into
``<parent>/<raw-root name>_<group lowercase>/``, together with
``acquisition.json`` (it carries the TR). Each new folder is a normal raw
dataset: ingest it with ``run_dataset --dataset <id>_<group>``, so the group
means are computed per diagnosis. Subjects missing from the table are reported
and left out; existing target folders are refused unless ``--force``.
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd

from multifunbrain.io import discover_timecourses


def read_groups(path: Path, id_col: str, group_col: str) -> dict[str, str]:
    """``{subject id: group}`` from a TSV / CSV / XLSX subject table."""
    if path.suffix == ".xlsx":
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")
    df = df.dropna(subset=[id_col, group_col])
    return {str(r[id_col]).strip(): str(r[group_col]).strip() for _, r in df.iterrows()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--groups", type=Path, required=True, help="subject table (tsv/csv/xlsx)")
    ap.add_argument("--id-col", default="ID")
    ap.add_argument("--group-col", default="group")
    ap.add_argument("--force", action="store_true", help="overwrite existing group folders")
    args = ap.parse_args()

    groups = read_groups(args.groups, args.id_col, args.group_col)
    files = discover_timecourses(args.raw_root)
    # Re-scans carry a ``_ses-…`` suffix on the subject id; the table keys bare ids.
    by_group: dict[str, list[Path]] = {}
    missing = set()
    for f in files:
        sid = f.subject.split("_ses-")[0]
        g = groups.get(sid)
        if g is None:
            missing.add(sid)
            continue
        by_group.setdefault(g, []).append(f.path)

    for g, paths in sorted(by_group.items()):
        out = args.raw_root.with_name(f"{args.raw_root.name}_{g.lower()}")
        if out.exists() and not args.force:
            raise SystemExit(f"{out} exists (use --force)")
        (out / "data").mkdir(parents=True, exist_ok=True)
        for p in paths:
            shutil.copy2(p, out / "data" / p.name)
        acq = args.raw_root / "acquisition.json"
        if acq.is_file():
            shutil.copy2(acq, out / "acquisition.json")
        n_subj = len(Counter(p.name.split("_ses-")[0] for p in paths))
        print(f"[split] {g}: {len(paths)} scans, {n_subj} subjects -> {out}")
    if missing:
        print(f"[split] {len(missing)} subjects not in the table, skipped: {sorted(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
