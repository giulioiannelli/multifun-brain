// Interactive 2-D network (Cytoscape). The server sends the edges to *draw* (a
// display-only thinning: spanning backbone + k strongest links per node by
// default) and preset layouts computed on that drawn graph: Kamada-Kawai,
// spring, spring grouped by atlas network, anatomical projections of the parcel
// centroids, and a ring grouped by network. The LRG tab reuses this component
// with its own MDS positions (layout "lrg") and community colours.
//
// Encodings: node colour = atlas network (or degree / strength ramp, or LRG
// community), node area = strength / degree in the analysed graph, edge width +
// darkness + opacity = |w| (percentile rank by default, so a narrow weight range
// still spreads), edge hue = sign when the graph is signed. Hubs carry a
// permanent label; every node has a hover tooltip; clicking a node (or a legend
// entry) highlights its neighbourhood (or the group). Colour / size / label
// controls restyle in place; layout / data changes remount.
import { useEffect, useMemo, useRef, useState } from "react";
import CytoscapeComponent from "react-cytoscapejs";
import type { Core, NodeSingular } from "cytoscape";
import type { PlotSpec } from "../../types";

type RGB = [number, number, number];
const clamp01 = (t: number) => (t < 0 ? 0 : t > 1 ? 1 : t);
function hexToRgb(hex: string): RGB {
  const h = hex.replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}
function mix(c1: RGB, c2: RGB, t: number): string {
  const u = clamp01(t);
  const c = [0, 1, 2].map((i) => Math.round(c1[i] + (c2[i] - c1[i]) * u));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

// Node ramp (degree / strength): light blue -> dark blue.
const RAMP_LO = hexToRgb("#c6dbef");
const RAMP_HI = hexToRgb("#08306b");
// Edge ramp for unsigned weights: pale slate -> near-black slate.
const EDGE_LO = hexToRgb("#cfd8dc");
const EDGE_HI = hexToRgb("#263238");
// Diverging for signed weights: blue (−) -> grey -> red (+).
const DIV_NEG = hexToRgb("#2166ac");
const DIV_MID = hexToRgb("#d9d9d9");
const DIV_POS = hexToRgb("#b2182b");
const INTER_EDGE = "#b0bec5";

export const LAYOUT_LABELS: Record<string, string> = {
  kamada: "Backbone · Kamada–Kawai",
  spring: "Backbone · force",
  grouped: "Force grouped by network",
  axial: "Anatomical · axial",
  sagittal: "Anatomical · sagittal",
  coronal: "Anatomical · coronal",
  ring: "Ring by network",
};

// Map |w| to [0,1]: percentile rank among the drawn edges (default), or a
// linear / sqrt / log law between the drawn min and max.
function makeNorm(edges: any[], mode: string) {
  const abs = edges.map((e) => Math.abs(e.weight) || 0);
  const sorted = [...abs].sort((a, b) => a - b);
  const n = sorted.length;
  const lo = n ? sorted[0] : 0;
  const hi = n ? sorted[n - 1] : 1;
  return (w: number): number => {
    const a = Math.abs(w) || 0;
    if (mode === "rank") {
      if (n <= 1) return 1;
      let l = 0, h = n;
      while (l < h) { const m = (l + h) >> 1; if (sorted[m] < a) l = m + 1; else h = m; }
      return l / (n - 1);
    }
    if (hi <= lo) return 1;
    if (mode === "log") {
      const floor = Math.max(lo, hi * 1e-3);
      return a <= floor ? 0 : clamp01(Math.log(a / floor) / Math.log(hi / floor));
    }
    const lin = clamp01((a - lo) / (hi - lo));
    return mode === "sqrt" ? Math.sqrt(lin) : lin;
  };
}

// Robust [5th, 95th] percentile range, so one weakly connected node doesn't
// push every other node to the maximum size / darkest colour.
function rangeOf(vals: number[]): [number, number] {
  if (!vals.length) return [0, 1];
  const s = [...vals].sort((a, b) => a - b);
  const q = (p: number) => s[Math.min(s.length - 1, Math.max(0, Math.round(p * (s.length - 1))))];
  const lo = q(0.05), hi = q(0.95);
  return hi > lo ? [lo, hi] : [s[0], s[s.length - 1]];
}
const unit = (v: number, [lo, hi]: [number, number]) => (hi > lo ? clamp01((v - lo) / (hi - lo)) : 0.5);

// Diameter with area ∝ t, between 6 and 20 px (times the user scale).
const diameter = (t: number, scale: number) => Math.sqrt(36 + (400 - 36) * clamp01(t)) * scale;

const fmt = (v: number) =>
  Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3);

type Hover = { x: number; y: number; d: any } | null;
const LABEL_FONT = 11;

// Orientation marks for the anatomical projections (neurological convention).
const ORIENT: Record<string, [string, string][]> = {
  axial: [["top", "anterior"], ["bottom", "posterior"], ["left", "L"], ["right", "R"]],
  sagittal: [["top", "superior"], ["bottom", "inferior"], ["left", "posterior"], ["right", "anterior"]],
  coronal: [["top", "superior"], ["bottom", "inferior"], ["left", "L"], ["right", "R"]],
};

export function NetworkGraph({
  spec,
  options = {},
}: {
  spec: PlotSpec;
  options?: Record<string, any>;
}) {
  const cyRef = useRef<Core | null>(null);
  const boxRef = useRef<HTMLDivElement | null>(null);
  const [hover, setHover] = useState<Hover>(null);
  const [focus, setFocus] = useState<{ kind: "node" | "group"; id: string } | null>(null);

  const nodes = (spec.nodes ?? []) as any[];
  const edges = (spec.edges ?? []) as any[];
  const layouts: Record<string, number[][]> = spec.layouts ?? {};
  const requested: string = options.layout ?? spec.default_layout ?? "kamada";
  const layout =
    requested === "lrg" || layouts[requested] ? requested : spec.default_layout ?? Object.keys(layouts)[0] ?? "lrg";
  const colorBy: string = options.colorBy ?? "network";
  const sizeBy: string = options.sizeBy ?? "strength";
  const nodeScale: number = options.nodeScale ?? 1;
  const edgeScale: number = options.edgeScale ?? 1;
  const edgeColorBy: string = options.edgeColorBy ?? "weight";
  const edgeScaleMode: string = options.edgeScaleMode ?? "rank";
  const labels: string = options.labels ?? "hubs";
  const communityColors: string[] | undefined = options.communityColors;

  const hasNeg: boolean = spec.has_negative ?? edges.some((e) => (e.weight ?? 0) < 0);
  const absMax: number = spec.w_absmax ?? Math.max(1e-9, ...edges.map((e) => Math.abs(e.weight) || 0));
  const absMin: number = spec.w_absmin ?? Math.min(absMax, ...edges.map((e) => Math.abs(e.weight) || 0));
  const strRange = useMemo(() => rangeOf(nodes.map((n) => Math.abs(n.strength) || 0)), [nodes]);
  const degRange = useMemo(() => rangeOf(nodes.map((n) => n.degree || 0)), [nodes]);
  const norm = useMemo(() => makeNorm(edges, edgeScaleMode), [edges, edgeScaleMode]);
  const hubs = useMemo(() => new Set<string>(spec.hubs ?? []), [spec.hubs]);
  const groupColor = useMemo(() => {
    const m: Record<string, string> = {};
    for (const n of nodes) m[n.id] = n.color;
    return m;
  }, [nodes]);

  const nodeColor = (n: any): string => {
    if (colorBy === "community" && communityColors) return communityColors[Number(n.id)] ?? n.color;
    if (colorBy === "degree") return mix(RAMP_LO, RAMP_HI, unit(n.degree || 0, degRange));
    if (colorBy === "strength") return mix(RAMP_LO, RAMP_HI, unit(Math.abs(n.strength) || 0, strRange));
    return n.color ?? "#888";
  };
  const nodeSize = (n: any): number =>
    sizeBy === "uniform"
      ? diameter(0.35, nodeScale)
      : sizeBy === "degree"
        ? diameter(unit(n.degree || 0, degRange), nodeScale)
        : diameter(unit(Math.abs(n.strength) || 0, strRange), nodeScale);
  const edgeStyle = (e: any) => {
    const t = norm(e.weight);
    let color: string;
    if (edgeColorBy === "network") color = e.intra ? groupColor[e.source] ?? INTER_EDGE : INTER_EDGE;
    else if (edgeColorBy === "uniform") color = "#90a4ae";
    else if (hasNeg) color = e.weight >= 0 ? mix(DIV_MID, DIV_POS, 0.35 + 0.65 * t) : mix(DIV_MID, DIV_NEG, 0.35 + 0.65 * t);
    else color = mix(EDGE_LO, EDGE_HI, 0.15 + 0.85 * t);
    return {
      width: (0.5 + 3.5 * t) * edgeScale,
      ecolor: color,
      eopacity: edgeColorBy === "network" && !e.intra ? 0.35 : 0.3 + 0.6 * t,
      z: Math.round(t * 100),
    };
  };
  const positions: number[][] | undefined = useMemo(
    () =>
      layout === "lrg"
        ? nodes.length && nodes[0].x != null
          ? nodes.map((n) => [Number(n.x) * 300, Number(n.y) * 300])
          : undefined
        : layouts[layout],
    [layout, nodes, layouts],
  );
  // Ring: put each label outside the circle, on the node's side.
  const ringSide = (i: number) => (positions && positions[i][0] < 0 ? "ring-l" : "ring-r");
  // Permanent labels: candidates (hubs, or every node) in order of strength,
  // greedily dropping any whose box would overlap an already placed label.
  const labelSet = useMemo(() => {
    const out = new Set<string>();
    if (labels === "none") return out;
    const cand = nodes
      .map((n, i) => ({ n, i }))
      .filter(({ n }) => labels === "all" || hubs.has(n.id))
      .sort((a, b) => Math.abs(b.n.strength || 0) - Math.abs(a.n.strength || 0));
    if (!positions) {
      cand.forEach(({ n }) => out.add(n.id));
      return out;
    }
    const placed: number[][] = [];
    for (const { n, i } of cand) {
      const [x, y] = positions[i];
      const r = nodeSize(n) / 2;
      const w = 0.6 * LABEL_FONT * String(n.label ?? n.name).length;
      const h = LABEL_FONT * 1.2;
      let box: number[];
      if (layout === "ring") {
        box = ringSide(i) === "ring-l" ? [x - r - 3 - w, y - h / 2, x - r - 3, y + h / 2] : [x + r + 3, y - h / 2, x + r + 3 + w, y + h / 2];
      } else {
        box = [x - w / 2, y + r + 1, x + w / 2, y + r + 1 + h];
      }
      if (placed.some((b) => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) continue;
      placed.push(box);
      out.add(n.id);
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [labels, nodes, hubs, positions, layout, sizeBy, nodeScale]);
  const showLabel = (id: string) => (labelSet.has(id) ? 1 : 0);

  const structKey = [
    spec.label, spec.filter, spec.sparsify, spec.display, spec.display_k, spec.edge_quantile,
    layout, spec.n_nodes, spec.n_edges_shown, spec.tau,
  ].join("|");

  useEffect(() => setHover(null), [structKey]);

  // Restyle in place when an encoding control changes (no re-layout).
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    const byId: Record<string, any> = {};
    for (const n of nodes) byId[n.id] = n;
    cy.batch(() => {
      cy.nodes().forEach((node) => {
        const n = byId[node.id()];
        if (!n) return;
        node.data({ color: nodeColor(n), size: nodeSize(n), lab: showLabel(n.id) });
      });
      cy.edges().forEach((edge) => {
        edge.data(edgeStyle(edge.data("raw")));
      });
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [colorBy, sizeBy, nodeScale, edgeScale, edgeColorBy, edgeScaleMode, labelSet, communityColors, norm]);

  // Highlight: a node's closed neighbourhood, or every node of one legend group.
  // A focused node id may not exist after the data changes; that just clears.
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.batch(() => {
      cy.elements().removeClass("faded hl");
      if (!focus) return;
      let keep;
      if (focus.kind === "node") {
        const n = cy.getElementById(focus.id);
        if (n.empty()) return;
        keep = n.closedNeighborhood();
      } else {
        const members = cy.nodes().filter((n) => n.data("group") === focus.id);
        keep = members.union(members.edgesWith(members));
      }
      cy.elements().not(keep).addClass("faded");
      keep.nodes().addClass("hl");
    });
  }, [focus, structKey]);

  if (spec.error) return <div className="plot-error">network: {spec.error}</div>;

  const elements = [
    ...nodes.map((n, i) => ({
      data: {
        id: n.id,
        label: n.label ?? n.name,
        group: n.group ?? n.network,
        color: nodeColor(n),
        size: nodeSize(n),
        lab: showLabel(n.id),
      },
      ...(layout === "ring" ? { classes: ringSide(i) } : {}),
      ...(positions ? { position: { x: positions[i][0], y: positions[i][1] } } : {}),
    })),
    ...edges.map((e, i) => ({
      data: { id: `e${i}`, source: e.source, target: e.target, raw: e, ...edgeStyle(e) },
    })),
  ];

  const stylesheet = [
    {
      selector: "node",
      style: {
        "background-color": "data(color)",
        width: "data(size)",
        height: "data(size)",
        label: "data(label)",
        "text-opacity": "data(lab)",
        "font-size": LABEL_FONT,
        "font-weight": 600,
        color: "#263238",
        "text-valign": "bottom",
        "text-halign": "center",
        "text-margin-y": 2,
        "text-outline-color": "#ffffff",
        "text-outline-width": 2,
        "text-outline-opacity": 0.9,
        "min-zoomed-font-size": 6,
        "border-width": 1,
        "border-color": "#37474f",
        "border-opacity": 0.55,
        "z-index": 10,
      },
    },
    {
      selector: "edge",
      style: {
        "line-color": "data(ecolor)",
        width: "data(width)",
        opacity: "data(eopacity)",
        "z-index": "data(z)",
        "curve-style": "haystack",
        "haystack-radius": 0,
      },
    },
    { selector: "node[lab > 0]", style: { "z-index": 20 } },
    { selector: "node.ring-l", style: { "text-halign": "left", "text-valign": "center", "text-margin-x": -3, "text-margin-y": 0 } },
    { selector: "node.ring-r", style: { "text-halign": "right", "text-valign": "center", "text-margin-x": 3, "text-margin-y": 0 } },
    { selector: "node.hover", style: { "text-opacity": 1, "border-width": 2, "border-color": "#1565c0", "border-opacity": 1 } },
    { selector: "node.hl", style: { "text-opacity": 1 } },
    { selector: ".faded", style: { opacity: 0.08, "text-opacity": 0 } },
    { selector: "node:selected", style: { "border-width": 3, "border-color": "#1565c0", "border-opacity": 1 } },
  ];

  const cyLayout = positions
    ? { name: "preset", padding: 28, fit: true }
    : { name: "cose", animate: false, padding: 28, nodeRepulsion: () => 9000, idealEdgeLength: () => 45 };

  // Events are bound once per Cytoscape instance (the cy callback fires on every render).
  function bind(cy: Core) {
    if (cyRef.current === cy) return;
    cyRef.current = cy;
    cy.on("mouseover", "node", (ev) => {
      const node = ev.target as NodeSingular;
      node.addClass("hover");
      const p = node.renderedPosition();
      const n = nodes.find((m) => m.id === node.id());
      setHover({ x: p.x, y: p.y, d: n });
    });
    cy.on("mouseout", "node", (ev) => {
      (ev.target as NodeSingular).removeClass("hover");
      setHover(null);
    });
    cy.on("tap", "node", (ev) => setFocus({ kind: "node", id: (ev.target as NodeSingular).id() }));
    cy.on("tap", (ev) => {
      if (ev.target === cy) setFocus(null);
    });
    cy.on("pan zoom", () => setHover(null));
  }

  function savePng() {
    const cy = cyRef.current;
    if (!cy) return;
    const uri = cy.png({ full: true, scale: 4, bg: "#ffffff" });
    const a = document.createElement("a");
    a.href = uri;
    a.download = `network_${String(spec.label).replace(/[^\w.-]+/g, "_")}_${layout}.png`;
    a.click();
  }

  // Strongest drawn links of the focused node, for the side panel.
  const focusNode = focus?.kind === "node" ? nodes.find((n) => n.id === focus.id) : null;
  const focusLinks = focusNode
    ? edges
        .filter((e) => e.source === focusNode.id || e.target === focusNode.id)
        .map((e) => ({ other: nodes.find((n) => n.id === (e.source === focusNode.id ? e.target : e.source)), w: e.weight }))
        .sort((a, b) => Math.abs(b.w) - Math.abs(a.w))
        .slice(0, 8)
    : [];

  const groups: any[] = spec.groups ?? [];
  const showGroups = (colorBy === "network" || !colorBy) && groups.length > 0;
  const displayText =
    spec.display === "backbone"
      ? `spanning backbone + ${spec.display_k} strongest link${spec.display_k === 1 ? "" : "s"} per node`
      : spec.display === "quantile"
        ? `edges with |w| in the top ${Math.round((1 - (spec.edge_quantile ?? 0)) * 100)}%`
        : spec.display === "all"
          ? "every edge"
          : "";
  const sizeRange = sizeBy === "degree" ? degRange : strRange;

  return (
    <div className="network-wrap">
      <div className="network-main">
        <div className="network-square" ref={boxRef}>
          <CytoscapeComponent
            key={structKey}
            cy={bind}
            elements={elements}
            stylesheet={stylesheet as any}
            layout={cyLayout as any}
            style={{ width: "100%", height: "100%" }}
            minZoom={0.2}
            maxZoom={6}
          />
          {hover?.d && (
            <div
              className="network-tooltip"
              style={{
                left: Math.min(hover.x + 12, (boxRef.current?.clientWidth ?? 600) - 230),
                top: hover.y + 12,
              }}
            >
              <div className="tt-title">{hover.d.name}</div>
              <div className="tt-row">
                <span className="swatch" style={{ background: hover.d.color }} />
                {hover.d.group ?? hover.d.network}
                {hover.d.hemisphere && hover.d.hemisphere !== "?" ? ` · ${hover.d.hemisphere}` : ""}
              </div>
              <div className="tt-row">
                degree <b>{hover.d.degree}</b> · strength <b>{fmt(hover.d.strength ?? 0)}</b>
              </div>
              {hover.d.shown_degree != null && (
                <div className="tt-row muted">{hover.d.shown_degree} links drawn · click to highlight</div>
              )}
            </div>
          )}
          {ORIENT[layout] && (
            <>
              {ORIENT[layout].map(([cls, txt]) => (
                <span key={cls} className={`network-orient ${cls}`}>{txt}</span>
              ))}
            </>
          )}
          <div className="network-tools">
            <button onClick={() => cyRef.current?.fit(undefined, 28)} title="Reset zoom / pan">Fit</button>
            <button onClick={savePng} title="Download a high-resolution PNG of the graph">PNG</button>
          </div>
        </div>
      </div>

      <aside className="network-legend">
        <div className="lg-block">
          <div className="lg-title">Drawn</div>
          <div className="lg-text">
            {spec.n_edges_shown ?? edges.length} of {spec.n_edges_total ?? edges.length} edges · {spec.n_nodes ?? nodes.length} nodes
            {displayText ? <> · {displayText}</> : null}
            {spec.sparsify && spec.sparsify !== "filter" ? <> · sparsify <b>{spec.sparsify}</b></> : null}
          </div>
          {layout !== "lrg" && <div className="lg-text muted">{LAYOUT_LABELS[layout] ?? layout}</div>}
        </div>

        {showGroups && (
          <div className="lg-block">
            <div className="lg-title">Node colour · {spec.group_title ?? "group"}</div>
            {groups.map((g) => (
              <button
                key={g.name}
                className={`lg-item${focus?.kind === "group" && focus.id === g.name ? " active" : ""}`}
                onClick={() => setFocus(focus?.kind === "group" && focus.id === g.name ? null : { kind: "group", id: g.name })}
                title="Highlight this group"
              >
                <span className="swatch" style={{ background: g.color }} />
                <span className="lg-name">{g.name}</span>
                <span className="lg-n">{g.n}</span>
              </button>
            ))}
          </div>
        )}
        {(colorBy === "degree" || colorBy === "strength") && (
          <div className="lg-block">
            <div className="lg-title">Node colour · {colorBy}</div>
            <div className="lg-ramp" style={{ background: `linear-gradient(90deg, ${mix(RAMP_LO, RAMP_HI, 0)}, ${mix(RAMP_LO, RAMP_HI, 1)})` }} />
            <div className="lg-ticks">
              <span>{fmt((colorBy === "degree" ? degRange : strRange)[0])}</span>
              <span>{fmt((colorBy === "degree" ? degRange : strRange)[1])}</span>
            </div>
          </div>
        )}

        {sizeBy !== "uniform" && (
          <div className="lg-block">
            <div className="lg-title">Node area · {sizeBy}</div>
            <div className="lg-sizes">
              {[0, 0.5, 1].map((t) => (
                <span key={t} className="lg-size">
                  <span className="dot" style={{ width: diameter(t, 1), height: diameter(t, 1) }} />
                  {fmt(sizeRange[0] + t * (sizeRange[1] - sizeRange[0]))}
                </span>
              ))}
            </div>
          </div>
        )}

        <div className="lg-block">
          <div className="lg-title">Edges · width {edgeColorBy === "weight" ? "+ shade " : ""}∝ |w|{edgeScaleMode === "rank" ? " (rank)" : ""}</div>
          {edgeColorBy === "weight" && (
            <>
              <div
                className="lg-ramp"
                style={{
                  background: hasNeg
                    ? `linear-gradient(90deg, ${mix(DIV_MID, DIV_NEG, 1)}, ${mix(DIV_MID, DIV_NEG, 0)}, ${mix(DIV_MID, DIV_POS, 0)}, ${mix(DIV_MID, DIV_POS, 1)})`
                    : `linear-gradient(90deg, ${mix(EDGE_LO, EDGE_HI, 0.15)}, ${mix(EDGE_LO, EDGE_HI, 1)})`,
                }}
              />
              <div className="lg-ticks">
                {hasNeg ? (
                  <>
                    <span>−{fmt(absMax)}</span>
                    <span>0</span>
                    <span>+{fmt(absMax)}</span>
                  </>
                ) : (
                  <>
                    <span>{fmt(absMin)}</span>
                    <span>{fmt(absMax)}</span>
                  </>
                )}
              </div>
            </>
          )}
          {edgeColorBy === "network" && (
            <div className="lg-text muted">coloured = within a group · grey = between groups</div>
          )}
        </div>

        <div className="lg-block">
          {focusNode ? (
            <>
              <div className="lg-title">
                <span className="swatch" style={{ background: focusNode.color }} /> {focusNode.name}
              </div>
              <div className="lg-text">
                {focusNode.group ?? focusNode.network} · degree {focusNode.degree} · strength {fmt(focusNode.strength ?? 0)}
              </div>
              <div className="lg-text muted">strongest drawn links</div>
              <ul className="lg-links">
                {focusLinks.map((l, i) => (
                  <li key={i}>
                    <span className="swatch" style={{ background: l.other?.color }} />
                    <span className="lg-name">{l.other?.name}</span>
                    <span className="lg-n">{fmt(l.w)}</span>
                  </li>
                ))}
              </ul>
              <button className="lg-clear" onClick={() => setFocus(null)}>clear selection</button>
            </>
          ) : (
            <div className="lg-text muted">
              Hover a node for details · click a node or a legend entry to highlight it · scroll to zoom,
              drag to pan.{labels === "hubs" ? " Labels: top-strength hubs." : ""}
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
