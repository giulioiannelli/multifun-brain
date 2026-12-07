import type { Dataset } from "../../types";

/** One side of a comparison: a result bundle and a label inside it. */
export type Selection = { id: string; label: string };

/** Filters (filtered networks) carried by BOTH selections, in catalog order. */
export function sharedFilters(datasets: Dataset[], a: Selection, b: Selection): string[] {
  const filtersOf = (s: Selection) =>
    datasets.find((d) => d.id === s.id)?.items.find((it) => it.label === s.label)?.filters ?? [];
  const fb = new Set(filtersOf(b));
  return filtersOf(a).filter((f) => fb.has(f));
}

/** Compact number for metric cards. */
export function fmt(v: unknown, digits = 3): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "–";
  const abs = Math.abs(v);
  if (abs !== 0 && (abs >= 1e4 || abs < 1e-3)) return v.toExponential(2);
  return v.toFixed(digits);
}
