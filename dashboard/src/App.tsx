import type { FeatureCollection } from "geojson";
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { climatology, health, LiveResult, simulate, SimResult, TWIN_URL } from "./api";
import { diffScale, VALUE_SCALES } from "./colour";
import { Legend } from "./components/Legend";
import { ImpactPanel } from "./components/ImpactPanel";
import { MapCanvas, Outlines } from "./components/MapCanvas";
import { Draft, ShockPainter } from "./components/ShockPainter";
import { Timeline } from "./components/Timeline";
import { UncertaintyView } from "./components/UncertaintyView";
import { runEnsemble, summarise } from "./ensemble";
import { DIFF_RANGE } from "./colour";
import { CHANNELS, flatten, N_CELLS, NLON } from "./grid";
import { coPilot, StateIndex } from "./impact/coPilot";
import { heatStressDays, imdCategory, rainDeparturePct } from "./impact/indices";
import { stateMasks } from "./impact/stateMasks";
import { buildPerturbation, ShockSpec } from "./shocks";

type Scenario = { key: string; label: string; year: number; doy: number; doy_sincos: [number, number]; init_states: number[][][][]; observed: number[][][][] };
type Branch = { prime: SimResult; multi: SimResult; clim: number[][][][] };
const STEPS = 10;
const DAY_MS = 86400000;
const dateOf = (year: number, doy: number) => new Date(Date.UTC(year, 0, 1) + (doy - 1) * DAY_MS);
const fmt = (d: Date) => d.toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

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
  const [specs, setSpecs] = useState<ShockSpec[]>([]);
  const [draft, setDraft] = useState<Draft>({ channel: 0, op: "add", value: 0, brush: 2, painting: false });
  const [painted, setPainted] = useState<Set<number>>(new Set());
  const [leftView, setLeftView] = useState<"prime" | "observed">("prime");

  useEffect(() => {
    fetch("/scenarios/index.json").then((r) => r.json()).then((ix) => { setIndex(ix); loadScenario(ix[1]?.key ?? ix[0].key); });
    Promise.all(["india_states", "india_nation", "region_countries"].map((n) => fetch(`/geo/${n}.geojson`).then((r) => r.json() as Promise<FeatureCollection>)))
      .then(([states, nation, land]) => setOutlines({ states, nation, land }));
    const ping = () => health().then((h) => setServer({ ok: h.status === "ready", name: h.model_name })).catch(() => setServer({ ok: false, name: "twin server offline" }));
    ping(); const t = setInterval(ping, 10000); return () => clearInterval(t);
  }, []);

  const loadScenario = (key: string) => fetch(`/scenarios/${key}.json`).then((r) => r.json()).then((s: Scenario) => { setScenario(s); setDay(1); });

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
  const b = live.result;
  const impact = useMemo(() => {
    if (!b || !masks.size) return { prime: [], multi: [], adv: [] };
    const prime = indicesFor(b.prime.rollout, b.clim, masks), multi = indicesFor(b.multi.rollout, b.clim, masks);
    return { prime, multi, adv: coPilot(prime, multi) };
  }, [b, masks]);

  const primeF = leftView === "observed" ? slice(scenario?.observed, day, channel) : slice(b?.prime.rollout, day, channel);
  const multiF = slice(b?.multi.rollout, day, channel);
  const diffF = useMemo(() => {
    const p = slice(b?.prime.rollout, day, channel), m = slice(b?.multi.rollout, day, channel);
    if (!p || !m) return null; const d = new Float32Array(N_CELLS); for (let k = 0; k < N_CELLS; k++) d[k] = m[k] - p[k]; return d;
  }, [b, day, channel]);

  const boxes = specs.flatMap((s) => (s.region.kind === "box" ? [s.region.box] : []));
  const paintedSpecs = useMemo(() => new Set(specs.flatMap((s) => (s.region.kind === "brush" ? s.region.cells.map(([i, j]) => i * NLON + j) : []))), [specs]);
  const allPainted = useMemo(() => new Set([...painted, ...paintedSpecs]), [painted, paintedSpecs]);
  const start = scenario ? dateOf(scenario.year, scenario.doy) : null;
  const ch = CHANNELS[channel];
  const err = live.status === "error" ? `Twin server unreachable (${TWIN_URL}). ${live.error}` : undefined;
  const loading = live.status === "loading";

  return (
    <div className="app">
      <header className="top">
        <div>
          <p className="eyebrow">Yugaantar DevForge · Track 2 · Multiverse of Monsoon</p>
          <h1>A climate digital twin of India <em>— and every India that could have been.</em></h1>
        </div>
        <div className={`status ${server.ok ? "status--ok" : "status--down"}`}>
          <span className="dot" />{server.name}
          {b && <span className="ms">{b.prime.inference_ms.toFixed(0)} ms / 10-day rollout</span>}
        </div>
      </header>

      <aside className="rail">
        <section className="panel">
          <h3>Starting state</h3>
          <div className="scenarios">
            {index.map((s) => <button key={s.key} className={`scen ${scenario?.key === s.key ? "scen--on" : ""}`} onClick={() => loadScenario(s.key)}>{s.label}</button>)}
          </div>
          <p className="hint">Real ERA5-derived states from the training set. Every map is a live call to the twin.</p>
        </section>
        <section className="panel">
          <h3>Field</h3>
          <div className="tabs">{CHANNELS.map((c, i) => <button key={c.key} className={i === channel ? "on" : ""} onClick={() => setChannel(i)}>{c.key}</button>)}</div>
        </section>
        <ShockPainter specs={specs} setSpecs={setSpecs} draft={draft} setDraft={setDraft} paintedCount={painted.size}
          commitPaint={() => { setSpecs([...specs, { channel: draft.channel, op: draft.op, value: draft.value, region: { kind: "brush", cells: [...painted].map((n) => [Math.floor(n / NLON), n % NLON]) } }]); setPainted(new Set()); setDraft({ ...draft, painting: false }); }}
          clearPaint={() => setPainted(new Set())} />
      </aside>

      <main className="stage">
        <div className="stage__head">
          <h2>{ch.label} <span>· day {day} after {start ? fmt(start) : "…"}{start && ` → ${fmt(new Date(start.getTime() + day * DAY_MS))}`}</span></h2>
          <div className="seg">
            <button className={leftView === "prime" ? "on" : ""} onClick={() => setLeftView("prime")}>Twin</button>
            <button className={leftView === "observed" ? "on" : ""} onClick={() => setLeftView("observed")}>Observed</button>
          </div>
        </div>
        <div className="maps">
          <MapCanvas field={primeF} scale={VALUE_SCALES[channel]} outlines={outlines} title={leftView === "observed" ? "Observed (reanalysis)" : "Timeline Prime"}
            subtitle={leftView === "observed" ? "what actually happened" : "unperturbed twin"} loading={leftView === "prime" && loading} error={leftView === "prime" ? err : undefined} />
          <MapCanvas field={multiF} scale={VALUE_SCALES[channel]} outlines={outlines} title="Multiverse" subtitle={specs.length ? `${specs.length} shock(s) applied` : "no shock"}
            boxes={boxes} painted={allPainted} accent brush={draft.brush} loading={loading} error={err}
            onPaint={draft.painting ? (cells) => setPainted((p) => { const q = new Set(p); cells.forEach(([i, j]) => i >= 0 && i < 32 && j >= 0 && j < 36 && q.add(i * NLON + j)); return q; }) : undefined} />
          <MapCanvas field={diffF} scale={diffScale(channel)} outlines={outlines} title="Ripple" subtitle="Multiverse − Prime" boxes={boxes} loading={loading} error={err} />
        </div>
        <div className="legends">
          <Legend scale={VALUE_SCALES[channel]} unit={ch.unit} label={ch.key} />
          <Legend scale={diffScale(channel)} unit={ch.unit} label={`Δ ${ch.key}`} />
        </div>
        <Timeline day={day} setDay={setDay} steps={STEPS} playing={playing} setPlaying={setPlaying} startLabel={start ? fmt(start) : "…"} />
        <UncertaintyView spread={ensSummary?.spread ?? null} pHeavy={ensSummary?.pHeavy ?? null} spreadMax={DIFF_RANGE[channel] / 2} unit={ch.unit}
          outlines={outlines} status={ens.status} error={ens.status === "error" ? ens.error : undefined} onRun={runEns} n={8} />
      </main>

      <aside className="right">
        <ImpactPanel prime={impact.prime} multi={impact.multi} advisories={impact.adv} hasShock={specs.length > 0} />
      </aside>
    </div>
  );
}
