// Compare tab: two selections A and B (any dataset / band / task / group /
// subject) and a set of tools to inspect how they differ:
//   • Matrices — the two matrices side by side, B − A, edge scatter, distributions,
//     most-changed regions and the per-region change on the glass brain;
//   • Node metrics — one node metric per region, A vs B, and the global metrics;
//   • Hierarchy (LRG) — Baker's gamma / cophenetic shift between the LRG trees.
import { useEffect, useMemo, useState } from "react";
import { HierarchyCompare } from "../components/compare/HierarchyCompare";
import { MatrixCompare } from "../components/compare/MatrixCompare";
import { NodeCompare } from "../components/compare/NodeCompare";
import type { Selection } from "../components/compare/types";
import { SelectorBar } from "../components/SelectorBar";
import type { Dataset } from "../types";

type Tool = "matrices" | "nodes" | "hierarchy";

const TOOLS: [Tool, string, string][] = [
  ["matrices", "Matrices", "Side-by-side matrices and their difference"],
  ["nodes", "Node metrics", "Per-region network metrics, A vs B"],
  ["hierarchy", "Hierarchy (LRG)", "Distance between the two LRG trees"],
];

// Seed A and B with two DIFFERENT results of the same bundle (a band pair when
// available), so the initial view is a real comparison, not a result vs itself.
function seed(datasets: Dataset[]): { a: Selection; b: Selection } | null {
  const d =
    datasets.find((x) => x.id === "schaefer100_april2026/bands" && x.items.length > 1) ??
    datasets.find((x) => x.id === "schaefer100_april2026/global" && x.items.length > 1) ??
    datasets.find((x) => x.items.length > 1) ??
    datasets.find((x) => x.items.length > 0) ??
    datasets[0];
  if (!d || !d.items[0]) return null;
  return {
    a: { id: d.id, label: d.items[0].label },
    b: { id: d.id, label: (d.items[1] ?? d.items[0]).label },
  };
}

export function CompareView({ datasets }: { datasets: Dataset[] }) {
  const init = useMemo(() => seed(datasets), [datasets]);
  const [a, setA] = useState<Selection | null>(null);
  const [b, setB] = useState<Selection | null>(null);
  const [tool, setTool] = useState<Tool>("matrices");

  useEffect(() => {
    if (init && a === null) {
      setA(init.a);
      setB(init.b);
    }
  }, [init, a]);

  const swap = () => {
    if (a && b) {
      setA(b);
      setB(a);
    }
  };

  return (
    <div className="explore">
      <div className="compare-selectors">
        <div className="compare-side">
          <div className="compare-tag compare-tag-a">A</div>
          <SelectorBar
            datasets={datasets}
            datasetId={a?.id ?? null}
            label={a?.label ?? null}
            onSelect={(id, label) => setA({ id, label })}
          />
        </div>
        <div className="compare-side">
          <div className="compare-tag compare-tag-b">B</div>
          <SelectorBar
            datasets={datasets}
            datasetId={b?.id ?? null}
            label={b?.label ?? null}
            onSelect={(id, label) => setB({ id, label })}
          />
          <button className="link-btn compare-swap" onClick={swap} title="Swap A and B">⇅ swap</button>
        </div>
      </div>

      <div className="compare-tools">
        {TOOLS.map(([k, txt, tip]) => (
          <button key={k} className={tool === k ? "active" : ""} title={tip} onClick={() => setTool(k)}>
            {txt}
          </button>
        ))}
      </div>

      {!a || !b ? (
        <div className="hint">Pick two results to compare.</div>
      ) : tool === "matrices" ? (
        <MatrixCompare a={a} b={b} datasets={datasets} />
      ) : tool === "nodes" ? (
        <NodeCompare a={a} b={b} datasets={datasets} />
      ) : (
        <HierarchyCompare a={a} b={b} />
      )}
    </div>
  );
}
