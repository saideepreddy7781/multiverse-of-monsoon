import { useState } from "react";
import { cssGradient, Scale } from "../colour";
import { Cell, Outlines, Plate } from "./Plate";

const SPREAD: Scale = { min: 0, max: 1, stops: [[0, [248, 250, 252]], [0.5, [196, 181, 253]], [1, [91, 33, 182]]] };
const PROB: Scale = { min: 0, max: 1, stops: [[0, [248, 250, 252]], [0.3, [167, 232, 222]], [0.7, [20, 160, 150]], [1, [15, 76, 92]]] };

type Props = { spread: Float32Array | null; pHeavy: Float32Array | null; spreadMax: number; unit: string; fieldName: string; outlines: Outlines;
  status: string; error?: string; onRun: () => void; n: number; hover: Cell | null; onHover: (e: React.PointerEvent<HTMLDivElement>) => void; onLeave: (e: React.PointerEvent<HTMLDivElement>) => void };

/** How sure is the twin? n runs from perturbed starts: spread of the chosen field, or the share of runs with heavy rain. */
export function UncertaintyView(p: Props) {
  const [view, setView] = useState<"spread" | "prob">("prob");
  const scale = view === "spread" ? { ...SPREAD, max: p.spreadMax } : PROB;
  const ran = p.spread !== null || p.status === "loading";
  return (
    <figure className="card mini">
      <figcaption>
        <span className="mini__title">Confidence</span>
        <span className="seg seg--mini">
          <button aria-pressed={view === "prob"} onClick={() => setView("prob")}>P(&gt;10 mm)</button>
          <button aria-pressed={view === "spread"} onClick={() => setView("spread")}>Spread</button>
        </span>
      </figcaption>
      <div className="mini__plate" onPointerMove={p.onHover} onPointerDown={p.onHover} onPointerLeave={p.onLeave}>
        <Plate field={view === "spread" ? p.spread : p.pHeavy} scale={scale} outlines={p.outlines} hover={p.hover} loading={p.status === "loading"} error={p.error}
          empty={<button className="btn btn--ink" onClick={p.onRun}>Run {p.n}-member ensemble</button>} />
      </div>
      <div className="mini__foot">
        <span className="minibar" style={{ background: cssGradient(scale) }} />
        <span>{view === "spread" ? `σ, 0–${p.spreadMax} ${p.unit}` : "runs > 10 mm/day"}</span>
        {ran && <button className="linkish mini__rerun" onClick={p.onRun} disabled={p.status === "loading"}>re-run</button>}
      </div>
    </figure>
  );
}
