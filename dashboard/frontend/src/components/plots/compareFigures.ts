// Plotly figure builders for the Compare tab's Matrices and Node-metrics tools.
// Specs come from /api/compare/matrices and /api/compare/nodes: both selections
// are already aligned on their shared regions (same order, same names), so every
// builder can pair A[i][j] with B[i][j] (or a[i] with b[i]) directly.
import type { PlotSpec } from "../../types";

export type Figure = { data: any[]; layout: Record<string, any> };
export type Zoom = { x?: [number, number]; y?: [number, number] } | null;

export const COLOR_A = "#B71C1C";
export const COLOR_B = "#1565C0";

// White-centred diverging scale: blue = lower in B, red = higher in B.
const DIVERGING: [number, string][] = [
  [0, "#08306b"], [0.25, "#4292c6"], [0.5, "#f7f7f7"], [0.75, "#ef6548"], [1, "#7f0000"],
];
// Sequential scale for non-negative network weights.
const SEQUENTIAL: [number, string][] = [
  [0, "#fff7ec"], [0.35, "#fdbb84"], [0.7, "#e34a33"], [1, "#7f0000"],
];

type Matrix = (number | null)[][];

function finite(v: number | null | undefined): v is number {
  return v !== null && v !== undefined && Number.isFinite(v);
}

/** Upper-triangle pairs finite in both A and B: values plus "rowName × colName". */
export function upperPairs(spec: PlotSpec): { a: number[]; b: number[]; text: string[] } {
  const A = spec.a as Matrix;
  const B = spec.b as Matrix;
  const names = spec.names as string[];
  const a: number[] = [];
  const b: number[] = [];
  const text: string[] = [];
  for (let i = 0; i < A.length; i++)
    for (let j = i + 1; j < A.length; j++) {
      const va = A[i][j];
      const vb = B[i][j];
      if (finite(va) && finite(vb)) {
        a.push(va);
        b.push(vb);
        text.push(`${names[i]} × ${names[j]}`);
      }
    }
  return { a, b, text };
}

/** Robust colour limit for the difference map: 99th percentile of |Δ|. */
export function robustLimit(z: Matrix, q = 0.99): number {
  const vals: number[] = [];
  for (let i = 0; i < z.length; i++)
    for (let j = i + 1; j < z.length; j++) {
      const v = z[i][j];
      if (finite(v)) vals.push(Math.abs(v));
    }
  if (!vals.length) return 1;
  vals.sort((x, y) => x - y);
  return vals[Math.min(vals.length - 1, Math.floor(q * (vals.length - 1)))] || 1;
}

/**
 * Network bands for the grouped order: a coloured strip along the top and left
 * edges (one segment per group) plus thin boundary lines inside the matrix.
 * Strips are in data coordinates so they follow the shared zoom.
 */
function groupShapes(spec: PlotSpec): { shapes: any[] } {
  if (spec.order !== "network") return { shapes: [] };
  const groups = spec.groups as string[];
  const colors = spec.group_colors as string[];
  const n = groups.length;
  const w = Math.max(1.2, n * 0.025); // strip thickness, in cells
  const shapes: any[] = [];
  let start = 0;
  for (let i = 1; i <= n; i++) {
    if (i === n || groups[i] !== groups[i - 1]) {
      const c = colors[start];
      const s0 = start - 0.5;
      const s1 = i - 0.5;
      shapes.push({ type: "rect", xref: "x", yref: "y", x0: s0, x1: s1, y0: -0.5 - w, y1: -0.5,
        fillcolor: c, line: { width: 0 }, layer: "above" });
      shapes.push({ type: "rect", xref: "x", yref: "y", y0: s0, y1: s1, x0: -0.5 - w, x1: -0.5,
        fillcolor: c, line: { width: 0 }, layer: "above" });
      if (i < n) {
        const line = { color: "rgba(0,0,0,0.45)", width: 0.8 };
        shapes.push({ type: "line", xref: "x", yref: "y", x0: s1, x1: s1, y0: -0.5, y1: n - 0.5, line });
        shapes.push({ type: "line", xref: "x", yref: "y", y0: s1, y1: s1, x0: -0.5, x1: n - 0.5, line });
      }
      start = i;
    }
  }
  return { shapes };
}

function axes(spec: PlotSpec, zoom: Zoom) {
  const n = spec.n as number;
  const pad = spec.order === "network" ? Math.max(1.2, n * 0.025) : 0;
  const idx = Array.from({ length: n }, (_, i) => i);
  const common = {
    tickfont: { size: 6 },
    showticklabels: false,
    tickvals: idx,
    ticktext: spec.names,
    showgrid: false,
    zeroline: false,
  };
  return {
    xaxis: { ...common, constrain: "domain", ...(zoom?.x ? { range: zoom.x } : { range: [-0.5 - pad, n - 0.5] }) },
    yaxis: {
      ...common,
      scaleanchor: "x",
      scaleratio: 1,
      constrain: "domain",
      ...(zoom?.y ? { range: zoom.y } : { range: [n - 0.5, -0.5 - pad] }),
    },
  };
}

/**
 * One matrix of the pair (A, B) or their difference, on numeric axes so the
 * three heatmaps can share one zoom window. Hover shows the region pair; the
 * difference map also shows A and B.
 */
export function buildPairHeatmap(
  spec: PlotSpec,
  which: "a" | "b" | "diff",
  opts: { zoom?: Zoom; diffLimit?: number; title?: string } = {},
): Figure {
  const z = spec[which] as Matrix;
  const names = spec.names as string[];
  const groups = spec.groups as string[];
  const isDiff = which === "diff";
  const hoverPair = (i: number, j: number) => `${names[i]} (${groups[i]})<br>${names[j]} (${groups[j]})`;
  const custom = z.map((row, i) =>
    row.map((_, j) =>
      isDiff
        ? [hoverPair(i, j), (spec.a as Matrix)[i][j], (spec.b as Matrix)[i][j]]
        : [hoverPair(i, j)],
    ),
  );

  let zmin: number, zmax: number, colorscale: [number, string][];
  if (isDiff) {
    const lim = opts.diffLimit ?? spec.dmax ?? 1;
    zmin = -lim;
    zmax = lim;
    colorscale = DIVERGING;
  } else {
    zmin = spec.zmin;
    zmax = spec.zmax;
    colorscale = spec.signed ? DIVERGING : SEQUENTIAL;
  }

  const trace = {
    type: "heatmap",
    z,
    zmin,
    zmax,
    colorscale,
    customdata: custom,
    hoverongaps: false,
    colorbar: { thickness: 10, len: 0.85 },
    hovertemplate: isDiff
      ? "%{customdata[0]}<br>B − A = <b>%{z:.3f}</b><br>A = %{customdata[1]:.3f} · B = %{customdata[2]:.3f}<extra></extra>"
      : "%{customdata[0]}<br>value = <b>%{z:.3f}</b><extra></extra>",
  };
  const { shapes } = groupShapes(spec);
  return {
    data: [trace],
    layout: {
      title: { text: opts.title ?? "", font: { size: 13 } },
      ...axes(spec, opts.zoom ?? null),
      shapes,
      margin: { l: 10, r: 10, t: 36, b: 10 },
      uirevision: "compare-matrices",
    },
  };
}

/** Edge weights of B against A (one point per region pair) with the identity line. */
export function buildPairScatter(spec: PlotSpec): Figure {
  const { a, b, text } = upperPairs(spec);
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of [...a, ...b]) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const padR = 0.04 * (hi - lo || 1);
  const range = [lo - padR, hi + padR];
  return {
    data: [
      {
        type: "scattergl",
        mode: "markers",
        x: a,
        y: b,
        text,
        marker: { size: 3, color: "#37474f", opacity: 0.35 },
        hovertemplate: "%{text}<br>A = %{x:.3f} · B = %{y:.3f}<extra></extra>",
        name: "region pairs",
      },
      {
        type: "scatter",
        mode: "lines",
        x: [lo, hi],
        y: [lo, hi],
        line: { color: "#f57c00", dash: "dash", width: 1.5 },
        hoverinfo: "skip",
        name: "A = B",
      },
    ],
    layout: {
      xaxis: { title: { text: `A · ${spec.label_a}` }, zeroline: false, range },
      yaxis: { title: { text: `B · ${spec.label_b}` }, zeroline: false, range },
      showlegend: false,
      height: 420,
      margin: { l: 60, r: 20, t: 20, b: 50 },
    },
  };
}

/** Overlaid edge-weight distributions of A and B, and of B − A. */
export function buildPairDistributions(spec: PlotSpec): Figure {
  const { a, b } = upperPairs(spec);
  const d = a.map((v, i) => b[i] - v);
  const hist = (x: number[], name: string, color: string, xaxis = "x", yaxis = "y") => ({
    type: "histogram", x, name, xaxis, yaxis, opacity: 0.55, nbinsx: 60,
    marker: { color }, hovertemplate: `${name}: %{x}<br>%{y} pairs<extra></extra>`,
  });
  return {
    data: [
      hist(a, "A", COLOR_A),
      hist(b, "B", COLOR_B),
      { ...hist(d, "B − A", "#6d4c41", "x2", "y2"), opacity: 0.8 },
    ],
    layout: {
      barmode: "overlay",
      grid: { rows: 2, columns: 1, pattern: "independent", roworder: "top to bottom" },
      xaxis: { title: { text: "edge weight" } },
      yaxis: { title: { text: "pairs" } },
      xaxis2: { title: { text: "B − A" }, zeroline: true, zerolinecolor: "#999" },
      yaxis2: { title: { text: "pairs" } },
      legend: { orientation: "h", y: 1.12 },
      height: 460,
      margin: { l: 55, r: 20, t: 30, b: 50 },
    },
  };
}

/** Regions whose links changed most: mean |B − A| (bar) with the signed mean Δ in hover. */
export function buildRoiChangeBars(spec: PlotSpec, n = 15): Figure {
  const names = spec.names as string[];
  const groups = spec.groups as string[];
  const colors = spec.group_colors as string[];
  const change = spec.roi_change as (number | null)[];
  const shift = spec.roi_shift as (number | null)[];
  const order = change
    .map((v, i) => [v, i] as [number | null, number])
    .filter((p): p is [number, number] => finite(p[0]))
    .sort((x, y) => y[0] - x[0])
    .slice(0, n)
    .reverse();
  return {
    data: [
      {
        type: "bar",
        orientation: "h",
        x: order.map(([v]) => v),
        y: order.map(([, i]) => names[i]),
        marker: { color: order.map(([, i]) => colors[i]) },
        customdata: order.map(([, i]) => [groups[i], shift[i]]),
        hovertemplate:
          "<b>%{y}</b> (%{customdata[0]})<br>mean |B − A| = %{x:.3f}<br>mean B − A = %{customdata[1]:.3f}<extra></extra>",
      },
    ],
    layout: {
      xaxis: { title: { text: "mean |B − A| over the region's links" } },
      yaxis: { automargin: true, tickfont: { size: 10 } },
      height: 460,
      margin: { l: 10, r: 20, t: 20, b: 50 },
    },
  };
}

/** One node metric per region: B against A, coloured by network group. */
export function buildNodeScatter(spec: PlotSpec): Figure {
  const a = spec.a as (number | null)[];
  const b = spec.b as (number | null)[];
  const names = spec.names as string[];
  const groups = spec.groups as string[];
  const colors = spec.group_colors as string[];
  const byGroup = new Map<string, number[]>();
  groups.forEach((g, i) => {
    if (finite(a[i]) && finite(b[i])) byGroup.set(g, [...(byGroup.get(g) ?? []), i]);
  });
  const vals = [...a, ...b].filter(finite);
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const data: any[] = [...byGroup.entries()].map(([g, idx]) => ({
    type: "scatter",
    mode: "markers",
    name: g,
    x: idx.map((i) => a[i]),
    y: idx.map((i) => b[i]),
    text: idx.map((i) => names[i]),
    marker: { size: 8, color: colors[idx[0]], line: { color: "#fff", width: 0.5 } },
    hovertemplate: `<b>%{text}</b> (${g})<br>A = %{x:.4g} · B = %{y:.4g}<extra></extra>`,
  }));
  data.push({
    type: "scatter", mode: "lines", x: [lo, hi], y: [lo, hi], name: "A = B",
    line: { color: "#f57c00", dash: "dash", width: 1.5 }, hoverinfo: "skip",
  });
  return {
    data,
    layout: {
      xaxis: { title: { text: `${spec.metric} · A` }, zeroline: false },
      yaxis: { title: { text: `${spec.metric} · B` }, zeroline: false },
      legend: { font: { size: 10 } },
      height: 460,
      margin: { l: 60, r: 20, t: 20, b: 50 },
    },
  };
}

/** Largest increases (B > A, red) and decreases (B < A, blue) of the node metric. */
export function buildNodeDeltaBars(spec: PlotSpec, n = 10): Figure {
  const names = spec.names as string[];
  const groups = spec.groups as string[];
  const diff = spec.diff as (number | null)[];
  const ranked = diff
    .map((v, i) => [v, i] as [number | null, number])
    .filter((p): p is [number, number] => finite(p[0]))
    .sort((x, y) => x[0] - y[0]);
  const down = ranked.slice(0, n).filter(([v]) => v < 0);
  const up = ranked.slice(-n).filter(([v]) => v > 0);
  const rows = [...down, ...up];
  return {
    data: [
      {
        type: "bar",
        orientation: "h",
        x: rows.map(([v]) => v),
        y: rows.map(([, i]) => names[i]),
        marker: { color: rows.map(([v]) => (v > 0 ? "#c62828" : "#1565c0")) },
        customdata: rows.map(([, i]) => [groups[i], (spec.a as number[])[i], (spec.b as number[])[i]]),
        hovertemplate:
          "<b>%{y}</b> (%{customdata[0]})<br>B − A = %{x:.4g}<br>A = %{customdata[1]:.4g} · B = %{customdata[2]:.4g}<extra></extra>",
      },
    ],
    layout: {
      xaxis: { title: { text: `${spec.metric}: B − A` }, zeroline: true, zerolinecolor: "#555" },
      yaxis: { automargin: true, tickfont: { size: 10 } },
      height: 460,
      margin: { l: 10, r: 20, t: 20, b: 50 },
    },
  };
}
