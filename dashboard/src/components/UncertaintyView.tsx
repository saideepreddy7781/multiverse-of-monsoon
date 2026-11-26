import { Scale } from "../colour";
import { MapCanvas, Outlines } from "./MapCanvas";

const SPREAD: Scale = { min: 0, max: 1, stops: [[0, [14, 22, 38]], [0.5, [120, 80, 160]], [1, [255, 210, 120]]] };
const PROB: Scale = { min: 0, max: 1, stops: [[0, [14, 22, 38]], [0.3, [28, 110, 130]], [0.7, [63, 193, 180]], [1, [240, 250, 220]]] };

type Props = { spread: Float32Array | null; pHeavy: Float32Array | null; spreadMax: number; unit: string; outlines: Outlines;
  status: string; error?: string; onRun: () => void; n: number };

export function UncertaintyView({ spread, pHeavy, spreadMax, unit, outlines, status, error, onRun, n }: Props) {
  return (
    <section className="uncert">
      <div className="uncert__head">
        <h3>Ensemble uncertainty <span>{n} twin runs from slightly perturbed starts (σ = 5 % of channel std, smoothed)</span></h3>
        <button className="btn btn--hot" onClick={onRun} disabled={status === "loading"}>{status === "loading" ? "running…" : spread ? "re-run ensemble" : `run ${n}-member ensemble`}</button>
      </div>
      {(spread || status !== "idle") && (
        <div className="maps maps--2">
          <MapCanvas field={spread} scale={{ ...SPREAD, max: spreadMax }} outlines={outlines} title="Ensemble spread" subtitle={`σ, 0–${spreadMax} ${unit}`} loading={status === "loading"} error={error} />
          <MapCanvas field={pHeavy} scale={PROB} outlines={outlines} title="P(rain > 10 mm/day)" subtitle="share of members" loading={status === "loading"} error={error} />
        </div>
      )}
    </section>
  );
}
