// Compare tool: the two selections' matrices side by side (same regions, same
// colour scale, one shared zoom window), their difference B − A, and the views
// that say where and how much they differ: edge-weight scatter, distributions,
// most-changed regions and the per-region change on the glass brain.
import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../../api/client";
import type { Dataset, PlotSpec } from "../../types";
import {
  buildPairDistributions,
  buildPairHeatmap,
  buildPairScatter,
  buildRoiChangeBars,
  robustLimit,
  type Zoom,
} from "../plots/compareFigures";
import { PlotlyFigure } from "../plots/PlotlyFigure";
import { fmt, sharedFilters, type Selection } from "./types";

type Source = "correlation" | "cleaned" | "network";

const SOURCES: [Source, string][] = [
  ["correlation", "Correlation"],
  ["cleaned", "MP-cleaned"],
  ["network", "Filtered network"],
];

function brainSrc(a: Selection, b: Selection, source: Source, filter: string, signed: boolean): string {
  const sp = new URLSearchParams({
    dataset_a: a.id, label_a: a.label, dataset_b: b.id, label_b: b.label,
    source, signed: String(signed),
  });
  if (source === "network" && filter) sp.set("filter", filter);
  return `/api/compare/matrices/brain?${sp.toString()}`;
}

export function MatrixCompare({ a, b, datasets }: { a: Selection; b: Selection; datasets: Dataset[] }) {
  const [source, setSource] = useState<Source>("correlation");
  const [order, setOrder] = useState<"atlas" | "network">("network");
  const [robust, setRobust] = useState(true);
  const [brainSigned, setBrainSigned] = useState(true);
  const filters = useMemo(() => sharedFilters(datasets, a, b), [datasets, a, b]);
  const [filter, setFilter] = useState<string>("");
  const effFilter = filters.includes(filter) ? filter : (filters[0] ?? "");

  const [spec, setSpec] = useState<PlotSpec | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [zoom, setZoom] = useState<Zoom>(null);

  useEffect(() => {
    let alive = true;
    setLoading(true); setErr(null);
    api
      .compareMatrices({
        dataset_a: a.id, label_a: a.label, dataset_b: b.id, label_b: b.label,
        source, order, filter: source === "network" ? effFilter : undefined,
      })
      .then((s) => { if (alive) { setSpec(s); setZoom(null); setLoading(false); } })
      .catch((e) => { if (alive) { setErr(String(e)); setLoading(false); } });
    return () => { alive = false; };
  }, [a.id, a.label, b.id, b.label, source, order, effFilter]);

  // One zoom window for A, B and B − A: whichever is zoomed drives the others.
  const onZoom = useCallback((e: Record<string, any>) => {
    if (e["xaxis.autorange"] || e["yaxis.autorange"]) { setZoom(null); return; }
    const x = e["xaxis.range"] ?? (e["xaxis.range[0]"] !== undefined ? [e["xaxis.range[0]"], e["xaxis.range[1]"]] : undefined);
    const y = e["yaxis.range"] ?? (e["yaxis.range[0]"] !== undefined ? [e["yaxis.range[0]"], e["yaxis.range[1]"]] : undefined);
    if (!x && !y) return;
    setZoom((z) => ({ x: x ?? z?.x, y: y ?? z?.y }));
  }, []);

  const ok = spec && !spec.error;
  const diffLimit = useMemo(
    () => (ok ? (robust ? robustLimit(spec.diff) : spec.dmax) : 1),
    [ok, spec, robust],
  );
  const figA = useMemo(() => (ok ? buildPairHeatmap(spec, "a", { zoom, title: `A · ${spec.label_a}` }) : null), [ok, spec, zoom]);
  const figB = useMemo(() => (ok ? buildPairHeatmap(spec, "b", { zoom, title: `B · ${spec.label_b}` }) : null), [ok, spec, zoom]);
  const figD = useMemo(
    () => (ok ? buildPairHeatmap(spec, "diff", { zoom, diffLimit, title: "B − A" }) : null),
    [ok, spec, zoom, diffLimit],
  );
  const figScatter = useMemo(() => (ok ? buildPairScatter(spec) : null), [ok, spec]);
  const figDist = useMemo(() => (ok ? buildPairDistributions(spec) : null), [ok, spec]);
  const figRoi = useMemo(() => (ok ? buildRoiChangeBars(spec) : null), [ok, spec]);
  const st = (ok ? spec.stats : {}) as Record<string, number>;
  // Network groups in matrix order (the colour strips along the matrix edges).
  const legend = useMemo(() => {
    if (!ok) return [] as [string, string][];
    const seen = new Map<string, string>();
    (spec.groups as string[]).forEach((g, i) => {
      if (!seen.has(g)) seen.set(g, (spec.group_colors as string[])[i]);
    });
    return [...seen.entries()];
  }, [ok, spec]);

  const heat = (fig: { data: any[]; layout: any } | null) =>
    fig ? (
      <div className="plot-square compare-square">
        <PlotlyFigure data={fig.data} layout={fig.layout} fill onRelayout={onZoom} />
      </div>
    ) : <div className="hint">…</div>;

  return (
    <>
      <div className="subbar">
        <div className="seg">
          <span>Matrix</span>
          {SOURCES.map(([k, txt]) => (
            <button key={k} className={source === k ? "active" : ""} onClick={() => setSource(k)}>{txt}</button>
          ))}
        </div>
        {source === "network" && filters.length > 0 && (
          <label>
            Filter
            <select value={effFilter} onChange={(e) => setFilter(e.target.value)}>
              {filters.map((f) => <option key={f} value={f}>{f}</option>)}
            </select>
          </label>
        )}
        <div className="seg">
          <span>Order</span>
          <button className={order === "network" ? "active" : ""} onClick={() => setOrder("network")}>By network</button>
          <button className={order === "atlas" ? "active" : ""} onClick={() => setOrder("atlas")}>Atlas</button>
        </div>
        <div className="seg">
          <span>Δ colour range</span>
          <button className={robust ? "active" : ""} onClick={() => setRobust(true)}>Robust (99%)</button>
          <button className={!robust ? "active" : ""} onClick={() => setRobust(false)}>Full</button>
        </div>
        {zoom && <button className="link-btn" onClick={() => setZoom(null)}>Reset zoom</button>}
      </div>

      {err ? (
        <div className="plot-error">Compare failed: {err}</div>
      ) : spec?.error ? (
        <div className="plot-error">{spec.error}</div>
      ) : !spec ? (
        <div className="hint">Loading matrices…</div>
      ) : (
        <>
          <div className="compare-metrics">
            <div className="metric-card" title="Pearson correlation between the A and B edge weights (upper triangle)">
              <span className="metric-label no-caps">edge r</span><span className="metric-val">{fmt(st.pearson_r)}</span>
            </div>
            <div className="metric-card" title="Spearman rank correlation between the edge weights">
              <span className="metric-label no-caps">edge ρ</span><span className="metric-val">{fmt(st.spearman_rho)}</span>
            </div>
            <div className="metric-card" title="Mean of B − A over region pairs">
              <span className="metric-label">mean B − A</span><span className="metric-val">{fmt(st.mean_diff)}</span>
            </div>
            <div className="metric-card" title="Mean absolute difference over region pairs">
              <span className="metric-label">mean |Δ|</span><span className="metric-val">{fmt(st.mean_abs_diff)}</span>
            </div>
            <div className="metric-card" title="‖B − A‖ / mean(‖A‖, ‖B‖), Frobenius norms">
              <span className="metric-label">rel. ‖Δ‖</span><span className="metric-val">{fmt(st.rel_frobenius)}</span>
            </div>
            {spec.signed && (
              <div className="metric-card" title="Region pairs whose correlation changes sign">
                <span className="metric-label">sign flips</span><span className="metric-val">{fmt(100 * st.sign_flip_fraction, 1)}%</span>
              </div>
            )}
            <div className="metric-card" title="Regions compared (shared by A and B)">
              <span className="metric-label">regions</span>
              <span className="metric-val">{spec.n}</span>
            </div>
          </div>
          {(spec.n_only_a > 0 || spec.n_only_b > 0) && (
            <div className="hint">
              Compared on the {spec.n} regions present in both: {spec.n_only_a} only in A, {spec.n_only_b} only in B
              {" "}(dead or disconnected regions are left out, never zero-filled).
            </div>
          )}
          {loading && <div className="hint">Recomputing…</div>}
          {order === "network" && (
            <div className="group-legend">
              {legend.map(([g, c]) => (
                <span key={g} className="group-chip"><span className="group-swatch" style={{ background: c }} />{g}</span>
              ))}
            </div>
          )}

          <div className="plot-grid">
            <section className="plot-card">
              <div className="plot-head"><h3><span className="compare-dot a" />A</h3></div>
              {heat(figA)}
            </section>
            <section className="plot-card">
              <div className="plot-head"><h3><span className="compare-dot b" />B</h3></div>
              {heat(figB)}
            </section>

            <section className="plot-card">
              <div className="plot-head"><h3>Difference B − A</h3></div>
              <p className="plot-caption">
                Red = stronger in B, blue = stronger in A. Same regions and order as A and B;
                zooming any of the three matrices zooms all of them (double-click to reset).
                {robust ? " Colour range clipped at the 99th percentile of |Δ| so a few outliers don't wash it out." : ""}
              </p>
              {heat(figD)}
            </section>
            <section className="plot-card">
              <div className="plot-head"><h3>Edge weights · B vs A</h3></div>
              <p className="plot-caption">
                One point per region pair. On the dashed line A = B; above it the link is stronger in B.
              </p>
              {figScatter && <PlotlyFigure data={figScatter.data} layout={figScatter.layout} height={420} />}
            </section>

            <section className="plot-card">
              <div className="plot-head"><h3>Weight distributions</h3></div>
              <p className="plot-caption">Edge weights of A and B overlaid (top) and the distribution of B − A (bottom).</p>
              {figDist && <PlotlyFigure data={figDist.data} layout={figDist.layout} height={460} />}
            </section>
            <section className="plot-card">
              <div className="plot-head"><h3>Regions whose links changed most</h3></div>
              <p className="plot-caption">
                Mean |B − A| over each region's links, coloured by network; hover for the signed mean.
              </p>
              {figRoi && <PlotlyFigure data={figRoi.data} layout={figRoi.layout} height={460} />}
            </section>

            <section className="plot-card wide">
              <div className="plot-head">
                <h3>Per-region change · glass brain</h3>
                <div className="seg">
                  <button className={brainSigned ? "active" : ""} onClick={() => setBrainSigned(true)}>mean B − A</button>
                  <button className={!brainSigned ? "active" : ""} onClick={() => setBrainSigned(false)}>mean |B − A|</button>
                </div>
              </div>
              <p className="plot-caption">
                {brainSigned
                  ? "Each region's average change over its links: red = more strongly connected in B, blue = in A."
                  : "Each region's average absolute change over its links, whatever the direction."}
                {" "}Drag to rotate, scroll to zoom.
              </p>
              {spec.brain_available ? (
                <iframe
                  key={brainSrc(a, b, source, effFilter, brainSigned)}
                  className="brain3d-frame"
                  src={brainSrc(a, b, source, effFilter, brainSigned)}
                  title="per-region change glass brain"
                  loading="lazy"
                />
              ) : (
                <div className="hint">Brain reprojection needs both results on the Schaefer-100 atlas.</div>
              )}
            </section>
          </div>
        </>
      )}
    </>
  );
}
