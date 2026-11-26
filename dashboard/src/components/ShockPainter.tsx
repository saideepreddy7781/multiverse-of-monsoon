import { CHANNELS } from "../grid";
import { PRESETS, ShockSpec } from "../shocks";

export type Draft = { channel: number; op: "add" | "scale"; value: number; brush: number; painting: boolean };

type Props = {
  specs: ShockSpec[]; setSpecs: (s: ShockSpec[]) => void;
  draft: Draft; setDraft: (d: Draft) => void;
  paintedCount: number; commitPaint: () => void; clearPaint: () => void;
};

const RANGES: Record<string, { add: [number, number, number]; scale: [number, number, number] }> = {
  t2m: { add: [-6, 6, 0.5], scale: [-0.02, 0.02, 0.005] },
  tp: { add: [-30, 60, 1], scale: [-1, 2, 0.05] },
  u10: { add: [-10, 10, 0.5], scale: [-1, 1, 0.05] },
  v10: { add: [-10, 10, 0.5], scale: [-1, 1, 0.05] },
  msl: { add: [-1500, 1500, 50], scale: [-0.01, 0.01, 0.001] },
  tcwv: { add: [-20, 20, 1], scale: [-0.5, 0.5, 0.05] },
};

export const describe = (s: ShockSpec) => {
  const ch = CHANNELS[s.channel];
  const v = s.op === "scale" ? `${s.value > 0 ? "+" : ""}${Math.round(s.value * 100)} %` : `${s.value > 0 ? "+" : ""}${s.channel === 4 ? s.value / 100 + " hPa" : s.value + " " + (s.channel === 0 ? "K" : ch.unit)}`;
  const where = s.region.kind === "box" ? `box ${s.region.box[0]}–${s.region.box[1]}°N ${s.region.box[2]}–${s.region.box[3]}°E` : `${s.region.cells.length} painted cells`;
  return `${ch.key} ${v} · ${where}`;
};

export function ShockPainter({ specs, setSpecs, draft, setDraft, paintedCount, commitPaint, clearPaint }: Props) {
  const key = CHANNELS[draft.channel].key, [lo, hi, step] = RANGES[key][draft.op];
  return (
    <section className="panel shock">
      <h3>Branch the multiverse</h3>
      <p className="hint">Presets are the judge's exact shocks. Or paint your own on the Multiverse map.</p>
      <div className="chips">
        {Object.entries(PRESETS).map(([k, p]) => (
          <button key={k} className="chip" title={p.blurb} onClick={() => setSpecs([...specs, ...p.specs])}>{p.label}</button>
        ))}
      </div>
      <div className="painter">
        <label>Field
          <select value={draft.channel} onChange={(e) => setDraft({ ...draft, channel: +e.target.value, value: 0 })}>
            {CHANNELS.map((c, i) => <option key={c.key} value={i}>{c.label}</option>)}
          </select>
        </label>
        <div className="seg">
          {(["add", "scale"] as const).map((op) => (
            <button key={op} className={draft.op === op ? "on" : ""} onClick={() => setDraft({ ...draft, op, value: 0 })}>{op === "add" ? "add Δ" : "scale %"}</button>
          ))}
        </div>
        <label>Strength <output>{draft.op === "scale" ? `${Math.round(draft.value * 100)} %` : draft.value}</output>
          <input type="range" min={lo} max={hi} step={step} value={draft.value} onChange={(e) => setDraft({ ...draft, value: +e.target.value })} />
        </label>
        <label>Brush <output>{2 * draft.brush - 1}×{2 * draft.brush - 1} cells</output>
          <input type="range" min={1} max={4} step={1} value={draft.brush} onChange={(e) => setDraft({ ...draft, brush: +e.target.value })} />
        </label>
        <div className="row">
          <button className={`btn ${draft.painting ? "btn--hot" : ""}`} onClick={() => setDraft({ ...draft, painting: !draft.painting })}>
            {draft.painting ? "painting… (drag on map)" : "✎ paint region"}</button>
          <button className="btn" disabled={!paintedCount || draft.value === 0} onClick={commitPaint}>add shock ({paintedCount})</button>
          <button className="btn btn--ghost" disabled={!paintedCount} onClick={clearPaint}>clear</button>
        </div>
      </div>
      {specs.length > 0 && (
        <div className="row"><button className="btn btn--ghost" onClick={() => setSpecs([])}>reset to Prime (remove all {specs.length})</button></div>
      )}
      <ol className="speclist">
        {specs.length === 0 && <li className="muted">No shock: Multiverse = Prime (null shock is exactly zero).</li>}
        {specs.map((s, n) => (
          <li key={n}><span>{describe(s)}</span><button aria-label="remove" onClick={() => setSpecs(specs.filter((_, m) => m !== n))}>×</button></li>
        ))}
      </ol>
    </section>
  );
}
