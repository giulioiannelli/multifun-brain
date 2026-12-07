// Compare tool: node metrics of A vs B on their shared regions — one metric per
// region (scatter against the identity line + largest increases / decreases) and
// the two results' global metrics side by side.
import { useEffect, useMemo, useState } from "react";
import { api } from "../../api/client";
import type { Dataset, PlotSpec } from "../../types";
import { buildNodeDeltaBars, buildNodeScatter } from "../plots/compareFigures";
import { PlotlyFigure } from "../plots/PlotlyFigure";
import { fmt, sharedFilters, type Selection } from "./types";

const METRIC_LABEL: Record<string, string> = {
  degree: "Degree",
  strength: "Strength",
  clustering: "Clustering",
  betweenness: "Betweenness",
  closeness: "Closeness",
  eigenvector_centrality: "Eigenvector centrality",
};

export function NodeCompare({ a, b, datasets }: { a: Selection; b: Selection; datasets: Dataset[] }) {
  const filters = useMemo(() => sharedFilters(datasets, a, b), [datasets, a, b]);
  const [filter, setFilter] = useState<string>("");
  const effFilter = filters.includes(filter) ? filter : (filters[0] ?? "");
  const [metric, setMetric] = useState("strength");

  const [spec, setSpec] = useState<PlotSpec | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setLoading(true); setErr(null);
    api
      .compareNodes({
        dataset_a: a.id, label_a: a.label, dataset_b: b.id, label_b: b.label,
        filter: effFilter || undefined, metric,
      })
      .then((s) => { if (alive) { setSpec(s); setLoading(false); } })
      .catch((e) => { if (alive) { setErr(String(e)); setLoading(false); } });
    return () => { alive = false; };
  }, [a.id, a.label, b.id, b.label, effFilter, metric]);

  const ok = spec && !spec.error;
  const figScatter = useMemo(() => (ok ? buildNodeScatter(spec) : null), [ok, spec]);
  const figBars = useMemo(() => (ok ? buildNodeDeltaBars(spec) : null), [ok, spec]);
  const st = (ok ? spec.stats : {}) as Record<string, number>;
  const metrics: string[] = ok ? spec.metrics : Object.keys(METRIC_LABEL);

  return (
    <>
      <div className="subbar">
        <label>
          Node metric
          <select value={ok ? spec.metric : metric} onChange={(e) => setMetric(e.target.value)}>
            {metrics.map((m) => <option key={m} value={m}>{METRIC_LABEL[m] ?? m}</option>)}
          </select>
        </label>
        {filters.length > 0 && (
          <label>
            Filter
            <select value={effFilter} onChange={(e) => setFilter(e.target.value)}>
              {filters.map((f) => <option key={f} value={f}>{f}</option>)}
            </select>
          </label>
        )}
        <span className="lrg-note">Metrics of the stored filtered network of each result.</span>
      </div>

      {err ? (
        <div className="plot-error">Compare failed: {err}</div>
      ) : spec?.error ? (
        <div className="plot-error">{spec.error}</div>
      ) : !spec ? (
        <div className="hint">Loading node metrics…</div>
      ) : (
        <>
          <div className="compare-metrics">
            <div className="metric-card" title="Pearson correlation of the metric across regions, A vs B">
              <span className="metric-label no-caps">r</span><span className="metric-val">{fmt(st.pearson_r)}</span>
            </div>
            <div className="metric-card" title="Spearman rank correlation: does the ranking of regions survive?">
              <span className="metric-label no-caps">ρ</span><span className="metric-val">{fmt(st.spearman_rho)}</span>
            </div>
            <div className="metric-card"><span className="metric-label">mean A</span><span className="metric-val">{fmt(st.mean_a)}</span></div>
            <div className="metric-card"><span className="metric-label">mean B</span><span className="metric-val">{fmt(st.mean_b)}</span></div>
            <div className="metric-card"><span className="metric-label">mean B − A</span><span className="metric-val">{fmt(st.mean_diff)}</span></div>
            <div className="metric-card" title="Regions present in both networks">
              <span className="metric-label">regions</span><span className="metric-val">{spec.n}</span>
            </div>
          </div>
          {loading && <div className="hint">Recomputing…</div>}

          <div className="plot-grid">
            <section className="plot-card">
              <div className="plot-head"><h3>{METRIC_LABEL[spec.metric] ?? spec.metric} · B vs A</h3></div>
              <p className="plot-caption">
                One point per region, coloured by network. Above the dashed line the region scores higher in B.
              </p>
              {figScatter && <PlotlyFigure data={figScatter.data} layout={figScatter.layout} height={460} />}
            </section>
            <section className="plot-card">
              <div className="plot-head"><h3>Largest changes</h3></div>
              <p className="plot-caption">The regions whose {spec.metric} rose most in B (red) and fell most (blue).</p>
              {figBars && <PlotlyFigure data={figBars.data} layout={figBars.layout} height={460} />}
            </section>

            <section className="plot-card wide">
              <div className="plot-head"><h3>Global metrics</h3></div>
              <table className="metrics-table">
                <thead>
                  <tr><th>metric</th><th>A</th><th>B</th><th>B − A</th></tr>
                </thead>
                <tbody>
                  {(spec.global as { metric: string; a: unknown; b: unknown; diff: number | null }[]).map((row) => (
                    <tr key={row.metric}>
                      <td>{row.metric}</td>
                      <td>{typeof row.a === "number" ? fmt(row.a, 4) : String(row.a)}</td>
                      <td>{typeof row.b === "number" ? fmt(row.b, 4) : String(row.b)}</td>
                      <td className={row.diff == null ? "" : row.diff > 0 ? "delta-up" : row.diff < 0 ? "delta-down" : ""}>
                        {row.diff == null ? "" : (row.diff > 0 ? "+" : "") + fmt(row.diff, 4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          </div>
        </>
      )}
    </>
  );
}
