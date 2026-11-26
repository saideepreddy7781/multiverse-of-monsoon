import { at, Box, BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL, boxMask, N_CELLS, NC, NLAT, NLON } from "./grid";

export type Region = { kind: "box"; box: Box } | { kind: "brush"; cells: [number, number][] };
/** "add": physical delta added to the cells. "scale": value x the current field (e.g. -0.4 = 40 % weaker). */
export type ShockSpec = { channel: number; op: "add" | "scale"; value: number; region: Region };

const regionMask = (r: Region): boolean[] => {
  if (r.kind === "box") return boxMask(r.box);
  const m = new Array<boolean>(N_CELLS).fill(false);
  for (const [i, j] of r.cells) if (i >= 0 && i < NLAT && j >= 0 && j < NLON) m[i * NLON + j] = true;
  return m;
};

/** Perturbation [6][32][36] (physical units) for the judge's "delta added to init_states[-1]" contract. */
export function buildPerturbation(specs: ShockSpec[], last: Float32Array): number[][][] {
  const d = new Float64Array(NC * N_CELLS);
  for (const s of specs) {
    const m = regionMask(s.region);
    for (let n = 0; n < N_CELLS; n++) {
      if (!m[n]) continue;
      const k = at(s.channel, 0, 0) + n;
      d[k] += s.op === "add" ? s.value : Math.fround(Math.fround(s.value) * last[k]);
    }
  }
  return Array.from({ length: NC }, (_, c) =>
    Array.from({ length: NLAT }, (_, i) => Array.from({ length: NLON }, (_, j) => d[at(c, i, j)])));
}

// The judge's two shocks, exactly as monsoon_r1.scoring.make_shock defines them.
export const WARM_OCEAN: ShockSpec[] = [
  { channel: 0, op: "add", value: 3.0, region: { kind: "box", box: BOX_BAY_OF_BENGAL } },
  { channel: 5, op: "scale", value: 0.15, region: { kind: "box", box: BOX_BAY_OF_BENGAL } },
];
export const MONSOON_STALL: ShockSpec[] = [
  { channel: 2, op: "scale", value: -0.4, region: { kind: "box", box: BOX_ARABIAN_SEA } },
  { channel: 3, op: "scale", value: -0.4, region: { kind: "box", box: BOX_ARABIAN_SEA } },
];
export const PRESETS: Record<string, { label: string; specs: ShockSpec[]; blurb: string }> = {
  warm_ocean: { label: "Warm Bay of Bengal", specs: WARM_OCEAN, blurb: "+3 K and +15 % moisture over the Bay of Bengal" },
  monsoon_stall: { label: "Monsoon stall", specs: MONSOON_STALL, blurb: "−40 % wind over the Arabian Sea" },
  heat_dome: { label: "Rajasthan heat dome", blurb: "+4 K over the Thar desert",
    specs: [{ channel: 0, op: "add", value: 4.0, region: { kind: "box", box: [24, 30, 69, 76] } }] },
  proto_cyclone: { label: "Proto-cyclone", blurb: "−8 hPa low + 20 % moisture, central Bay",
    specs: [{ channel: 4, op: "add", value: -800, region: { kind: "box", box: [13, 17, 86, 90] } },
            { channel: 5, op: "scale", value: 0.2, region: { kind: "box", box: [13, 17, 86, 90] } }] },
};
