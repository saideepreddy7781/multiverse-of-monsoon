import { PRESETS, ShockSpec } from "../shocks";

/** How a custom shock is expressed per field, in words people use ("40 % weaker wind"), not in model operators. */
export const COMPOSE = [
  { name: "Temperature", op: "add", min: -6, max: 6, step: 0.5, def: 3, unit: "°C", toValue: (v: number) => v },
  { name: "Rain", op: "scale", min: -100, max: 200, step: 10, def: -50, unit: "% rain", toValue: (v: number) => v / 100 },
  { name: "Wind east–west", op: "scale", min: -100, max: 100, step: 10, def: -40, unit: "% wind", toValue: (v: number) => v / 100 },
  { name: "Wind north–south", op: "scale", min: -100, max: 100, step: 10, def: -40, unit: "% wind", toValue: (v: number) => v / 100 },
  { name: "Pressure", op: "add", min: -15, max: 15, step: 1, def: -8, unit: "hPa", toValue: (v: number) => v * 100 },
  { name: "Moisture", op: "scale", min: -50, max: 50, step: 5, def: 20, unit: "% moisture", toValue: (v: number) => v / 100 },
] as const;
export const FIELD_NAMES = COMPOSE.map((c) => c.name);

export type Custom = { channel: number; amount: number; brush: number; open: boolean };

const signed = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v)}`;
const amountLabel = (c: number, v: number) => `${signed(v)} ${COMPOSE[c].unit}`;
export const toSpec = (c: Custom, cells: [number, number][]): ShockSpec =>
  ({ channel: c.channel, op: COMPOSE[c.channel].op, value: COMPOSE[c.channel].toValue(c.amount), region: { kind: "brush", cells } });
const describeCustom = (s: ShockSpec) => {
  const c = COMPOSE[s.channel], v = c.op === "scale" ? Math.round(s.value * 100) : s.channel === 4 ? s.value / 100 : s.value;
  return `${c.name} ${amountLabel(s.channel, v)} · ${s.region.kind === "brush" ? `${s.region.cells.length} cells` : "box"}`;
};
const JUDGED = new Set(["warm_ocean", "monsoon_stall"]);

type Props = {
  presetKey: string | null; choosePreset: (k: string | null) => void;
  customSpecs: ShockSpec[]; removeCustom: (n: number) => void; reset: () => void;
  custom: Custom; setCustom: (c: Custom) => void; paintedCount: number; applyCustom: () => void; clearPaint: () => void;
  busy: boolean;
};

export function BranchDeck(p: Props) {
  const c = COMPOSE[p.custom.channel];
  const any = p.presetKey !== null || p.customSpecs.length > 0;
  return (
    <section className={`card ${any ? "" : "card--invite"}`}>
      <header className="card__head">
        <span className="step">1</span>
        <div><h3>Branch the multiverse</h3><p>Change the starting state; the twin re-runs ten days live.</p></div>
      </header>

      <div className="presets">
        {Object.entries(PRESETS).map(([k, pr]) => (
          <button key={k} className="preset" aria-pressed={p.presetKey === k} onClick={() => p.choosePreset(p.presetKey === k ? null : k)}>
            <span className="preset__name">{pr.label}{JUDGED.has(k) && <i>judge test</i>}</span>
            <span className="preset__blurb">{pr.blurb}</span>
          </button>
        ))}
      </div>

      <button className={`composer__toggle ${p.custom.open ? "is-open" : ""}`} onClick={() => p.setCustom({ ...p.custom, open: !p.custom.open })}>
        <span>✎ Paint your own shock</span><span aria-hidden>{p.custom.open ? "−" : "+"}</span>
      </button>
      {p.custom.open && (
        <div className="composer">
          <div className="composer__row"><span className="lbl">What</span>
            <div className="pills">{COMPOSE.map((f, i) => (
              <button key={f.name} aria-pressed={p.custom.channel === i} onClick={() => p.setCustom({ ...p.custom, channel: i, amount: f.def })}>{f.name}</button>
            ))}</div>
          </div>
          <div className="composer__row"><span className="lbl">How much</span>
            <div className="amount">
              <input type="range" min={c.min} max={c.max} step={c.step} value={p.custom.amount} aria-label="shock strength"
                onChange={(e) => p.setCustom({ ...p.custom, amount: +e.target.value })} />
              <output>{amountLabel(p.custom.channel, p.custom.amount)}</output>
            </div>
          </div>
          <div className="composer__row"><span className="lbl">Where</span>
            <div className="where">
              <span className={p.paintedCount ? "" : "nudge"}>{p.paintedCount ? `${p.paintedCount} cells painted` : "Drag across the big map ←"}</span>
              <div className="pills pills--tight">{[1, 2, 3].map((b) => (
                <button key={b} aria-pressed={p.custom.brush === b} onClick={() => p.setCustom({ ...p.custom, brush: b })}>{["S", "M", "L"][b - 1]}</button>
              ))}</div>
            </div>
          </div>
          <div className="composer__actions">
            <button className="btn btn--primary" disabled={!p.paintedCount || p.custom.amount === 0} onClick={p.applyCustom}>Apply shock</button>
            <button className="btn" disabled={!p.paintedCount} onClick={p.clearPaint}>Clear paint</button>
          </div>
        </div>
      )}

      <div className="active">
        {!any && <p className="quiet">No shock yet: the Multiverse is identical to Timeline Prime (a zero shock changes nothing, exactly).</p>}
        {p.presetKey && <div className="active__item"><span>{PRESETS[p.presetKey].label}</span><button aria-label="remove" onClick={() => p.choosePreset(null)}>✕</button></div>}
        {p.customSpecs.map((s, n) => (
          <div key={n} className="active__item active__item--custom"><span>{describeCustom(s)}</span><button aria-label="remove" onClick={() => p.removeCustom(n)}>✕</button></div>
        ))}
        {any && <button className="linkish" onClick={p.reset}>{p.busy ? "re-running…" : "Reset to Timeline Prime"}</button>}
      </div>
    </section>
  );
}
