import { useState } from "react";
import type { Advisory, StateIndex } from "../impact/coPilot";
import { CATEGORY_ORDER } from "../impact/indices";

const AXIS = 80;                                       // departure axis: -80 % .. +80 %
const pos = (v: number) => `${((Math.max(-AXIS, Math.min(AXIS, v)) + AXIS) / (2 * AXIS)) * 100}%`;
const pct = (v: number | null) => (v === null ? "—" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(0)}%`);
const tone = (c: string) => c.replace(/\s/g, "-").toLowerCase();
const SHORT: Record<string, string> = { "Dadra and Nagar Haveli and Daman and Diu": "Dadra & NH, Daman & Diu", "Andaman and Nicobar": "Andaman & Nicobar", "Jammu and Kashmir": "Jammu & Kashmir" };
const name = (s: string) => SHORT[s] ?? s;

type Row = { state: string; a: StateIndex; b: StateIndex; delta: number };

function Track({ a, b, shock }: { a: number | null; b: number | null; shock: boolean }) {
  return (
    <span className="track" aria-hidden>
      <span className="track__normal" style={{ left: pos(-19), right: `calc(100% - ${pos(19)})` }} />
      <span className="track__zero" style={{ left: pos(0) }} />
      {shock && a !== null && b !== null && (
        <span className={`track__shift ${b < a ? "is-drier" : "is-wetter"}`} style={{ left: pos(Math.min(a, b)), right: `calc(100% - ${pos(Math.max(a, b))})` }} />
      )}
      {a !== null && <span className={`track__dot ${shock ? "is-prime" : ""}`} style={{ left: pos(a) }} />}
      {shock && b !== null && <span className="track__dot is-multi" style={{ left: pos(b) }} />}
    </span>
  );
}

export function ImpactPanel({ prime, multi, advisories, hasShock, branchName }: {
  prime: StateIndex[]; multi: StateIndex[]; advisories: Advisory[]; hasShock: boolean; branchName: string;
}) {
  const [all, setAll] = useState(false);
  const m = new Map(multi.map((x) => [x.state, x]));
  const rows: Row[] = prime.filter((p) => p.pct !== null && m.get(p.state)?.pct != null)
    .map((a) => { const b = m.get(a.state)!; return { state: a.state, a, b, delta: (b.pct ?? 0) - (a.pct ?? 0) }; });
  const sorted = hasShock ? [...rows].sort((x, y) => Math.abs(y.delta) - Math.abs(x.delta)) : [...rows].sort((x, y) => (x.a.pct ?? 0) - (y.a.pct ?? 0));
  const shown = all ? sorted : sorted.slice(0, 8);
  const moved = rows.filter((r) => Math.abs(r.delta) >= 1).length;
  const top = hasShock ? sorted[0] : undefined;
  const counts = CATEGORY_ORDER.map((c) => ({ c, n: prime.filter((p) => p.cat === c).length }));
  const total = counts.reduce((s, x) => s + x.n, 0) || 1;
  const heat = prime.filter((p) => p.heatDays > 0 || (m.get(p.state)?.heatDays ?? 0) > 0);

  return (
    <section className="card impact">
      <header className="card__head">
        <span className="step">2</span>
        <div><h3>Kharif Monsoon Stress Co-pilot</h3><p>10-day rainfall departure from normal per state, in IMD bands, from every live run.</p></div>
      </header>

      {!prime.length ? <p className="quiet">Waiting for the twin…</p> : hasShock ? (
        <div className="verdict">
          <p className="verdict__big">{advisories.length ? `${advisories.length} state${advisories.length > 1 ? "s" : ""} change outlook` : "No state changes IMD band"}</p>
          <p className="verdict__small">
            {branchName} shifts rain in {moved} state{moved === 1 ? "" : "s"} by ≥ 1 pt
            {top && Math.abs(top.delta) >= 1 && <>; most in <b>{name(top.state)}</b> ({pct(top.a.pct)} → {pct(top.b.pct)})</>}.
          </p>
        </div>
      ) : (
        <div className="verdict">
          <p className="verdict__big">Prime outlook, next 10 days</p>
          <div className="dist" role="img" aria-label="states per IMD band">
            {counts.filter((x) => x.n).map((x) => <span key={x.c} className={`dist__seg cat--${tone(x.c)}`} style={{ flex: x.n / total }} title={`${x.c}: ${x.n}`}>{x.n}</span>)}
          </div>
          <div className="dist__key">{counts.filter((x) => x.n).map((x) => <span key={x.c}><i className={`cat--${tone(x.c)}`} />{x.c}</span>)}</div>
        </div>
      )}

      {advisories.length > 0 && (
        <div className="advisories">
          {advisories.map((a) => (
            <article key={a.state} className={`adv adv--${a.kind}`}>
              <b>{name(a.state)} <span>{a.kind === "heat" ? `${a.heatPrime} → ${a.heatMulti} heat days` : `${a.from} → ${a.to}`}</span></b>
              <p>{a.text}</p>
            </article>
          ))}
        </div>
      )}

      {prime.length > 0 && (
        <div className="movers">
          <div className="movers__head">
            <span>{hasShock ? "Biggest movers" : "Driest first"}</span>
            <span className="axis"><span>−{AXIS}%</span><span>normal</span><span>+{AXIS}%</span></span>
          </div>
          <ol className="movers__list">
            {shown.map((r) => (
              <li key={r.state} className={hasShock && Math.abs(r.delta) < 1 ? "is-flat" : ""}>
                <span className="movers__state">{name(r.state)}</span>
                <Track a={r.a.pct} b={r.b.pct} shock={hasShock} />
                <span className="movers__num">{hasShock ? <>{pct(r.a.pct)}<i>→</i><b>{pct(r.b.pct)}</b></> : <b>{pct(r.a.pct)}</b>}</span>
              </li>
            ))}
          </ol>
          {sorted.length > 8 && <button className="linkish" onClick={() => setAll(!all)}>{all ? "Show fewer" : `Show all ${sorted.length} states`}</button>}
          {hasShock && <p className="legend-inline"><i className="dot-prime" />Prime <i className="dot-multi" />Multiverse <i className="band" />IMD normal (±19 %)</p>}
        </div>
      )}

      {heat.length > 0 && (
        <p className="heatline">Heat stress (≥ 4.5 K above normal): {heat.map((h) => `${name(h.state)} ${h.heatDays}${hasShock ? `→${m.get(h.state)?.heatDays ?? 0}` : ""} d`).join(" · ")}</p>
      )}
    </section>
  );
}
