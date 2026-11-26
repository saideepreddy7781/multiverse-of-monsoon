import type { FeatureCollection } from "geojson";
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { climatology, health, LiveResult, simulate, SimResult, TWIN_URL } from "./api";
import { DIFF_RANGE, diffScale, VALUE_SCALES } from "./colour";
import { BranchDeck, COMPOSE, Custom, FIELD_NAMES, toSpec } from "./components/BranchDeck";
import { CompareMap } from "./components/CompareMap";
import { ImpactPanel } from "./components/ImpactPanel";
import { Legend } from "./components/Legend";
import { Cell, cellAt, Outlines, Plate } from "./components/Plate";
import { Timeline } from "./components/Timeline";
import { UncertaintyView } from "./components/UncertaintyView";
import { runEnsemble, summarise } from "./ensemble";
import { CHANNELS, flatten, LAT, LON, N_CELLS, NLON } from "./grid";
import { coPilot, StateIndex } from "./impact/coPilot";
import { heatStressDays, imdCategory, rainDeparturePct } from "./impact/indices";
import { stateMasks } from "./impact/stateMasks";
import { buildPerturbation, PRESETS, ShockSpec } from "./shocks";

type Scenario = { key: string; label: string; year: number; doy: number; doy_sincos: [number, number]; init_states: number[][][][]; observed: number[][][][] };
type Branch = { prime: SimResult; multi: SimResult; clim: number[][][][] };
const STEPS = 10;
const SHORT_FIELDS = ["Temp", "Rain", "Wind E–W", "Wind N–S", "Pressure", "Moisture"];
const DAY_MS = 86400000;
const dateOf = (year: number, doy: number) => new Date(Date.UTC(year, 0, 1) + (doy - 1) * DAY_MS);
const fmt = (d: Date, year = true) => d.toLocaleDateString("en-IN", { day: "numeric", month: "short", ...(year ? { year: "numeric" } : {}), timeZone: "UTC" });
const fmtV = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
const signed = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : "±"}${fmtV(Math.abs(v))}`;

/** One day/channel of a [steps,6,32,36] array as display units. */
function slice(a: number[][][][] | undefined, day: number, c: number): Float32Array | null {
  if (!a) return null;
  const f = flatten(a[day - 1][c]); const { offset, scale } = CHANNELS[c];
  for (let k = 0; k < f.length; k++) f[k] = (f[k] + offset) * scale;
  return f;
}

function indicesFor(roll: number[][][][], clim: number[][][][], masks: Map<string, Uint8Array>): StateIndex[] {
  const tp = roll.map((d) => flatten(d[1])), ctp = clim.map((d) => flatten(d[1]));
  const t = roll.map((d) => flatten(d[0])), ct = clim.map((d) => flatten(d[0]));
  return [...masks].map(([state, m]) => { const pct = rainDeparturePct(tp, ctp, m); return { state, pct, cat: imdCategory(pct), heatDays: heatStressDays(t, ct, m) }; });
}

export default function App() {
  const [, rerender] = useReducer((x: number) => x + 1, 0);
  const live = useRef(new LiveResult<Branch>()).current;
  const ens = useRef(new LiveResult<number[][][][][]>()).current;
  const [index, setIndex] = useState<{ key: string; label: string }[]>([]);
  const [scenario, setScenario] = useState<Scenario | null>(null);
  const [outlines, setOutlines] = useState<Outlines>({ states: null, nation: null, land: null });
  const [server, setServer] = useState<{ ok: boolean; name: string }>({ ok: false, name: "connecting…" });
  const [channel, setChannel] = useState(1);
  const [day, setDay] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [presetKey, setPresetKey] = useState<string | null>(null);
  const [customSpecs, setCustomSpecs] = useState<ShockSpec[]>([]);
  const [custom, setCustom] = useState<Custom>({ channel: 0, amount: COMPOSE[0].def, brush: 2, open: false });
  const [painted, setPainted] = useState<Set<number>>(new Set());
  const [leftView, setLeftView] = useState<"prime" | "observed">("prime");
  const [hover, setHover] = useState<Cell | null>(null);

  useEffect(() => {
    fetch("/scenarios/index.json").then((r) => r.json()).then((ix) => { setIndex(ix); loadScenario(ix[1]?.key ?? ix[0].key); });
    Promise.all(["india_states", "india_nation", "region_countries"].map((n) => fetch(`/geo/${n}.geojson`).then((r) => r.json() as Promise<FeatureCollection>)))
      .then(([states, nation, land]) => setOutlines({ states, nation, land }));
    const ping = () => health().then((h) => setServer({ ok: h.status === "ready", name: h.model_name })).catch(() => setServer({ ok: false, name: "twin server offline" }));
    ping(); const t = setInterval(ping, 10000); return () => clearInterval(t);
  }, []);

  useEffect(() => {   // arrow keys step through forecast days (not while a slider or form control has focus)
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest("input, select, textarea, [role=slider]")) return;
      if (e.key === "ArrowRight") { setPlaying(false); setDay((d) => Math.min(STEPS, d + 1)); }
      if (e.key === "ArrowLeft") { setPlaying(false); setDay((d) => Math.max(1, d - 1)); }
    };
    window.addEventListener("keydown", onKey); return () => window.removeEventListener("keydown", onKey);
  }, []);

  const loadScenario = (key: string) => fetch(`/scenarios/${key}.json`).then((r) => r.json()).then((s: Scenario) => { setScenario(s); setDay(1); });
  const specs = useMemo(() => [...(presetKey ? PRESETS[presetKey].specs : []), ...customSpecs], [presetKey, customSpecs]);

  const run = useCallback(() => {
    if (!scenario) return;
    const last = flatten(scenario.init_states[2]);
    const pert = specs.length ? buildPerturbation(specs, last) : null;
    const base = { init_states: scenario.init_states, doy_sincos: scenario.doy_sincos, steps: STEPS };
    live.run(async () => {
      const [prime, multi, c] = await Promise.all([simulate({ ...base, perturbation: null }), simulate({ ...base, perturbation: pert }),
        climatology(scenario.doy_sincos, STEPS)]);
      return { prime, multi, clim: c.clim };
    }).then(rerender);
    rerender();
  }, [scenario, specs, live]);

  useEffect(() => { ens.result = null; ens.status = "idle"; run(); }, [run, ens]);

  const runEns = () => {
    if (!scenario) return;
    const pert = specs.length ? buildPerturbation(specs, flatten(scenario.init_states[2])) : null;
    ens.run(() => runEnsemble({ init_states: scenario.init_states, doy_sincos: scenario.doy_sincos, steps: STEPS, perturbation: pert }, 8, 0.05, 1)).then(rerender);
    rerender();
  };
  const ensSummary = useMemo(() => {
    if (!ens.result) return null;
    const s = summarise(ens.result, day, channel); const { scale } = CHANNELS[channel];
    for (let k = 0; k < s.spread.length; k++) s.spread[k] *= scale;
    return s;
  }, [ens.result, day, channel]);

  const masks = useMemo(() => (outlines.states ? stateMasks(outlines.states) : new Map<string, Uint8Array>()), [outlines.states]);
  const cellState = useMemo(() => {
    const names: (string | null)[] = new Array(N_CELLS).fill(null);
    masks.forEach((m, s) => m.forEach((v, k) => { if (v && !names[k]) names[k] = s; }));
    return names;
  }, [masks]);
  const b = live.result;
  const impact = useMemo(() => {
    if (!b || !masks.size) return { prime: [], multi: [], adv: [] };
    const prime = indicesFor(b.prime.rollout, b.clim, masks), multi = indicesFor(b.multi.rollout, b.clim, masks);
    return { prime, multi, adv: coPilot(prime, multi) };
  }, [b, masks]);

  const hasShock = specs.length > 0;
  const primeF = useMemo(() => slice(b?.prime.rollout, day, channel), [b, day, channel]);
  const multiF = useMemo(() => slice(b?.multi.rollout, day, channel), [b, day, channel]);
  const obsF = useMemo(() => slice(scenario?.observed, day, channel), [scenario, day, channel]);
  const diffF = useMemo(() => {
    if (!primeF || !multiF || !hasShock) return null;
    const d = new Float32Array(N_CELLS); for (let k = 0; k < N_CELLS; k++) d[k] = multiF[k] - primeF[k]; return d;
  }, [primeF, multiF, hasShock]);

  const boxes = specs.flatMap((s) => (s.region.kind === "box" ? [s.region.box] : []));
  const paintedSpecs = useMemo(() => new Set(customSpecs.flatMap((s) => (s.region.kind === "brush" ? s.region.cells.map(([i, j]) => i * NLON + j) : []))), [customSpecs]);
  const allPainted = useMemo(() => new Set([...painted, ...paintedSpecs]), [painted, paintedSpecs]);
  const start = scenario ? dateOf(scenario.year, scenario.doy) : null;
  const dayDate = (d: number) => (start ? fmt(new Date(start.getTime() + d * DAY_MS), false) : "…");
  const ch = CHANNELS[channel];
  const err = live.status === "error" ? `Twin server unreachable at ${TWIN_URL}. Start it with: python serve.py --port 8000` : undefined;
  const loading = live.status === "loading";
  const branchName = presetKey ? PRESETS[presetKey].label + (customSpecs.length ? " + custom" : "") : "Your custom shock";
  const probeMove = (e: React.PointerEvent<HTMLDivElement>) => setHover(cellAt(e));

  // a pulse ring radiates from wherever a newly applied shock sits (box centres, painted-stroke centroids)
  const [pulse, setPulse] = useState<{ key: number; points: [number, number][] }>({ key: 0, points: [] });
  useEffect(() => {
    if (!specs.length) return;
    const pts = specs.map((sp): [number, number] => {
      if (sp.region.kind === "box") { const [la0, la1, lo0, lo1] = sp.region.box; return [(((lo0 + lo1) / 2 - 65) / 36) * 100, ((38 - (la0 + la1) / 2) / 32) * 100]; }
      const c = sp.region.cells; const i = c.reduce((a, x) => a + x[0], 0) / c.length, j = c.reduce((a, x) => a + x[1], 0) / c.length;
      return [((j + 0.5) / 36) * 100, ((31.5 - i) / 32) * 100];
    });
    setPulse((q) => ({ key: q.key + 1, points: [...new Map(pts.map((x) => [x.join(), x])).values()] }));
  }, [specs]);

  const probe = hover && (() => {
    const k = hover[0] * NLON + hover[1];
    if (!primeF || !multiF) return null;
    const left = leftView === "observed" && obsF ? obsF[k] : primeF[k];
    return (<>
      <span className="chip__where">{cellState[k] ?? "Open sea"}<i>{LAT[hover[0]].toFixed(1)}°N {LON[hover[1]].toFixed(1)}°E</i></span>
      <span className="chip__row"><i>{leftView === "observed" ? "Reality" : "Prime"}</i><b>{fmtV(left)}</b></span>
      {hasShock && <span className="chip__row chip__row--multi"><i>Multiverse</i><b>{fmtV(multiF[k])}</b></span>}
      {hasShock && <span className={`chip__row ${multiF[k] - primeF[k] < 0 ? "neg" : "pos"}`}><i>Δ</i><b>{signed(multiF[k] - primeF[k])}</b></span>}
      <span className="chip__unit">{ch.unit}</span>
    </>);
  })();

  return (
    <div className="app">
      <section className="stage">
        <div className="hero">
          <CompareMap left={leftView === "observed" ? obsF : primeF} right={multiF} scale={VALUE_SCALES[channel]} outlines={outlines}
            leftLabel={leftView === "observed" ? "Reality" : "Prime"} leftSub=""
            rightLabel="Multiverse" rightSub={hasShock ? branchName : ""}
            boxes={boxes} painted={allPainted} hover={hover} setHover={setHover} brush={custom.brush}
            onPaint={custom.open ? (cells) => setPainted((p) => { const q = new Set(p); cells.forEach(([i, j]) => i >= 0 && i < 32 && j >= 0 && j < 36 && q.add(i * NLON + j)); return q; }) : undefined}
            loading={loading} leftLoading={leftView === "prime" && loading} error={err} probe={probe} pulse={pulse} />
        </div>

        <header className="hud hud--top">
          <div className="brand">
            <span className="brand__name">Multiverse of Monsoon</span>
            <select value={scenario?.key ?? ""} onChange={(e) => loadScenario(e.target.value)} aria-label="starting state">
              {index.map((sc) => <option key={sc.key} value={sc.key}>{sc.label}</option>)}
            </select>
          </div>
          <div className="glass fields" role="tablist" aria-label="field">
            {SHORT_FIELDS.map((n, i) => <button key={n} role="tab" aria-selected={i === channel} onClick={() => setChannel(i)} title={FIELD_NAMES[i]}>{n}</button>)}
            <span className="fields__sep" />
            <button role="tab" aria-selected={leftView === "observed"} onClick={() => setLeftView(leftView === "observed" ? "prime" : "observed")} title="compare against the real reanalysis">Reality</button>
          </div>
          <div className={`status ${server.ok ? "is-ok" : "is-down"}`}>
            <span className="status__dot" /><span>{server.name}</span>
            {b && server.ok && <b>{b.prime.inference_ms.toFixed(0)}<i>ms</i></b>}
          </div>
        </header>

        <div className="thumbs">
          <figure className="thumb glass">
            <figcaption><span>Ripple</span><i>Multiverse − Prime</i></figcaption>
            <div className="thumb__plate" onPointerMove={probeMove} onPointerLeave={() => setHover(null)}>
              <Plate field={diffF} scale={diffScale(channel)} outlines={outlines} boxes={boxes} hover={hover} loading={hasShock && loading} error={err} empty={<span>No shock</span>} />
            </div>
            <Legend scale={diffScale(channel)} unit={ch.unit} diverging />
          </figure>
          <UncertaintyView spread={ensSummary?.spread ?? null} pHeavy={ensSummary?.pHeavy ?? null} spreadMax={DIFF_RANGE[channel] / 2} unit={ch.unit}
            fieldName={FIELD_NAMES[channel]} outlines={outlines} status={ens.status} error={ens.status === "error" ? ens.error : undefined} onRun={runEns} n={8}
            hover={hover} onHover={probeMove} onLeave={() => setHover(null)} />
        </div>

        <footer className="hud hud--bottom">
          <div className="when">
            <span className="when__date">{dayDate(day)}</span>
            <span className="when__meta">day {day} of {STEPS}<br />from {start ? fmt(start) : "…"}</span>
          </div>
          <Timeline day={day} setDay={setDay} steps={STEPS} playing={playing} setPlaying={setPlaying} dateOf={dayDate} />
          <div className="hud__legend"><span>{FIELD_NAMES[channel]}</span><Legend scale={VALUE_SCALES[channel]} unit={ch.unit} /></div>
        </footer>
      </section>

      <aside className="deck">
        <div className="glass panel">
          <BranchDeck presetKey={presetKey} choosePreset={setPresetKey} customSpecs={customSpecs}
            removeCustom={(n) => setCustomSpecs(customSpecs.filter((_, m) => m !== n))}
            reset={() => { setPresetKey(null); setCustomSpecs([]); setPainted(new Set()); }}
            custom={custom} setCustom={setCustom} paintedCount={painted.size} busy={loading}
            applyCustom={() => { setCustomSpecs([...customSpecs, toSpec(custom, [...painted].map((n) => [Math.floor(n / NLON), n % NLON]))]); setPainted(new Set()); }}
            clearPaint={() => setPainted(new Set())} />
        </div>
        <div className="glass panel">
          <ImpactPanel prime={impact.prime} multi={impact.multi} advisories={impact.adv} hasShock={hasShock} branchName={branchName} />
        </div>
      </aside>
    </div>
  );
}
