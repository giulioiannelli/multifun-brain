// Compare tool: LRG hierarchies of A vs B — Baker's gamma + cophenetic r, a per-ROI
// cophenetic "shift" reprojected onto the brain, observed-vs-null distribution, and
// the top reorganised/stable regions (the collaborator's fig6, interactive).
import { useEffect, useMemo, useState } from "react";
import { api } from "../../api/client";
import type { PlotSpec } from "../../types";
import { CompareBrain } from "../plots/CompareBrain";
import { buildCompareBars, buildCompareHist } from "../plots/figures";
import { PlotlyFigure } from "../plots/PlotlyFigure";
import type { Selection } from "./types";

export function HierarchyCompare({ a, b }: { a: Selection; b: Selection }) {
  const [nullKind, setNullKind] = useState<"none" | "strength">("none");
  const [nSurr, setNSurr] = useState<number>(60);
  const backbone = "lans";

  const [spec, setSpec] = useState<PlotSpec | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setLoading(true); setErr(null);
    api
      .compare({
        dataset_a: a.id, label_a: a.label,
        dataset_b: b.id, label_b: b.label,
        null_kind: nullKind, n_surrogates: nSurr, backbone,
      })
      .then((s) => { if (alive) { setSpec(s); setLoading(false); } })
      .catch((e) => { if (alive) { setErr(String(e)); setLoading(false); } });
    return () => { alive = false; };
  }, [a.id, a.label, b.id, b.label, nullKind, nSurr]);

  const histFig = useMemo(() => (spec && !spec.error ? buildCompareHist(spec) : null), [spec]);
  const barsFig = useMemo(() => (spec && !spec.error ? buildCompareBars(spec) : null), [spec]);
  const calibrated = spec?.metric === "calibrated";
  const fmt = (v: unknown) => (typeof v === "number" ? v.toFixed(3) : "…");

  return (
    <>
      <div className="subbar">
        <div className="seg">
          <span>Null model</span>
          <button className={nullKind === "none" ? "active" : ""} onClick={() => setNullKind("none")}>
            None (raw shift)
          </button>
          <button className={nullKind === "strength" ? "active" : ""} onClick={() => setNullKind("strength")}>
            Strength-preserving
          </button>
        </div>
        {nullKind === "strength" && (
          <label>
            Surrogates
            <select value={nSurr} onChange={(e) => setNSurr(Number(e.target.value))}>
              {[40, 60, 100, 200].map((v) => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          </label>
        )}
        <span className="lrg-note">
          LANS backbone · τ<sub>min</sub> hierarchy · {calibrated ? "calibrated" : "raw"} cophenetic shift
        </span>
      </div>

      {err ? (
        <div className="plot-error">Compare failed: {err}</div>
      ) : spec?.error ? (
        <div className="plot-error">{spec.error}</div>
      ) : !spec && loading ? (
        <div className="hint">Computing comparison{nullKind === "strength" ? " + nulls (a few seconds)…" : "…"}</div>
      ) : spec ? (
        <>
          <div className="compare-metrics">
            <div className="metric-card"><span className="metric-label no-caps">Baker's γ</span><span className="metric-val">{fmt(spec.bakers_gamma)}</span></div>
            <div className="metric-card"><span className="metric-label no-caps">cophenetic r</span><span className="metric-val">{fmt(spec.cophenetic_r)}</span></div>
            <div className="metric-card"><span className="metric-label">ROIs in common</span><span className="metric-val">{spec.n_common}</span></div>
          </div>

          {loading && <div className="hint">Recomputing…</div>}

          <div className="plot-grid">
            <section className="plot-card wide">
              <div className="plot-head"><h3>Who reorganised most · glass brain</h3></div>
              <p className="plot-caption">
                Per-ROI {calibrated ? "calibrated" : ""} cophenetic shift reprojected onto the brain —
                {calibrated ? " red = reorganised beyond the null, blue = more stable than the null." : " brighter = more reorganised between A and B."}
                {" "}Drag to rotate, scroll to zoom. Available for Schaefer-100 results.
              </p>
              {spec.brain_available ? (
                <CompareBrain
                  datasetA={a.id} labelA={a.label}
                  datasetB={b.id} labelB={b.label}
                  nullKind={nullKind} nSurrogates={nSurr} backbone={backbone}
                />
              ) : (
                <div className="hint">Brain reprojection needs both results on the Schaefer-100 atlas.</div>
              )}
            </section>

            <section className="plot-card">
              <div className="plot-head"><h3>Observed vs null</h3></div>
              <p className="plot-caption">
                Distribution of per-ROI shifts. {nullKind === "strength"
                  ? "The observed shifts (red) vs the pooled strength-preserving null (grey) — mass to the right of the null means reorganisation beyond chance."
                  : "Turn on the strength-preserving null to calibrate against chance."}
              </p>
              {histFig ? (
                <PlotlyFigure data={histFig.data} layout={histFig.layout} height={histFig.layout.height ?? 340} />
              ) : <div className="hint">…</div>}
            </section>

            <section className="plot-card">
              <div className="plot-head"><h3>Top reorganised / stable</h3></div>
              <p className="plot-caption">
                The regions that changed hierarchical position most (red) and least (blue) between A and B.
              </p>
              {barsFig ? (
                <PlotlyFigure data={barsFig.data} layout={barsFig.layout} height={barsFig.layout.height ?? 420} />
              ) : <div className="hint">…</div>}
            </section>
          </div>
        </>
      ) : (
        <div className="hint">Pick two results to compare.</div>
      )}
    </>
  );
}
