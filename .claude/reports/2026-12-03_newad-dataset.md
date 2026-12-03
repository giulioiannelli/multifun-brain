# 2026-12-03 — NewAD dataset (Maria, hand-off 2026-11-20)

**Dataset id:** `schaefer100_newad2026` → raw `data/raw_data_schaefer100_newad2026/`,
bundles `data/correlation_matrices_results/schaefer100_newad2026/{global,bands,patients}`.

## What arrived
- 116 resting-state ROI timeseries, fMRIPrep/XCP naming
  `sub-…_ses-…_task-rest_run-1_space-MNI152NLin2009cAsym_res-02_atlas-Schaefer100Parcels17Networks_desc-preproc_timeseries.1D`,
  flat in `data/` (no per-subject folders), each 488 timepoints × 100 parcels, no NaN / constant columns.
- `utils/subjects.xlsx` (sheet `NewAD`): ID, `ses NewAD`, `ses AMRIDE`, group, age, sex, schooling.
  100 subjects with data — 45 HC, 30 MCI, 25 AD. 98 scans match the NewAD session, 18 the AMRIDE
  session; 16 subjects have both (longitudinal / cross-study re-scan).
- `utils/` also ships the Schaefer100 **17Networks** dseg (`.nii.gz`) and its label `.tsv`.

## Decisions
- **Parser:** new third filename scheme in `multifunbrain.io.timeseries` (`desc-<proc>_timeseries.1D`);
  discovery now globs `*.1D`. Existing datasets discover byte-identically (checked).
- **Repeat sessions:** a subject with the same `(task, processing)` in >1 session is exposed as
  `sub-<id>_ses-<date>` (one entry per scan); single-session subjects keep the bare id.
- **Ingest variant = `[<task>_]<processing>`** → labels `global/rest_preproc`, `band/rest_preproc/<band>`,
  `patient/<subj>/rest_preproc[/<band>]`.
- **Group mean = all 116 scans** (AD+MCI+HC, both sessions) — same recipe as the other kw sets.
  Diagnostic-group means (AD vs MCI vs HC) are **not** yet computed: they need a `group` facet.
- **gamma** = 100/488 ≈ 0.205, from the data shape.
- **TR = 0.98 s is ASSUMED** (same N=488 as the November-2025 resting-state BOLD protocol, overlapping
  subjects) — recorded as `tr_assumed: true` in `acquisition.json`. It sets the Hz scale of the EMD
  bands; **confirm with Maria**, and re-ingest if different.

## Open issue spotted (pre-existing, all Schaefer datasets)
`data/schaefer_2018/` ships only the **7Networks** order files, while every Schaefer dataset
(April, Nov-2025, NewAD) is parcellated with **17Networks**. Same parcels, but a different
ordering/labels → region names/coordinates in the dashboard may be mis-assigned. Maria's
`utils/*17Networks_dseg.tsv` is the authoritative label list to fix this.

## Update — split by diagnosis (same day)
At the user's request the cohort is also exposed as three datasets, one per diagnostic group,
via `scripts/raw_ingest/split_by_group.py` (subject table → per-group raw folders, then the
normal `run_dataset` ingest), so each group's `global` / `bands` mean is computed **within**
that group:

| dataset id | scans | subjects |
|---|---|---|
| `schaefer100_newad2026_ad` | 25 | 25 |
| `schaefer100_newad2026_hc` | 61 | 45 (all 16 re-scanned subjects are HC) |
| `schaefer100_newad2026_mci` | 30 | 30 |

The group table is `utils/subjects.tsv`, a stdlib conversion of `subjects.xlsx` (openpyxl is not
in the env; the script also reads `.xlsx` directly when it is). The HC group mean includes both
sessions of the re-scanned subjects (61 scans for 45 people), so they weigh twice in that mean.
The spreadsheet flags one MCI subject with a different pathology (Lewy bodies), and they are
currently **included** in the MCI group.
