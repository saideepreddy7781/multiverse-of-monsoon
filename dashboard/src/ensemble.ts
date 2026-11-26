// Ensemble uncertainty: N deterministic twin runs from slightly perturbed starting states.
// The server stays deterministic (null shock = identical output); spread comes only from the inputs.
import { simulate, SimRequest } from "./api";
import { N_CELLS, NC, NLAT, NLON } from "./grid";

// Physical per-channel std from the organisers' stats.json (t2m, tp, u10, v10, msl, tcwv).
export const CHANNEL_STD = [13.46, 7.55, 2.9, 2.43, 619.0, 20.49];

function mulberry32(a: number) {
  return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

/** Shock (may be null) + spatially smoothed (3x3 box) Gaussian noise of sigmaFrac x channel std. */
export function memberPerturbation(shock: number[][][] | null, seed: number, member: number, sigmaFrac: number): number[][][] {
  const rnd = mulberry32(seed * 7919 + member * 104729 + 1);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  return Array.from({ length: NC }, (_, c) => {
    const raw = Array.from({ length: NLAT }, () => Array.from({ length: NLON }, gauss));
    return Array.from({ length: NLAT }, (_, i) => Array.from({ length: NLON }, (_, j) => {
      let s = 0, n = 0;
      for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) { const a = i + di, b = j + dj; if (a >= 0 && a < NLAT && b >= 0 && b < NLON) { s += raw[a][b]; n++; } }
      return (shock ? shock[c][i][j] : 0) + sigmaFrac * CHANNEL_STD[c] * (s / n) * 3; // x3 restores ~unit variance after the 3x3 mean
    }));
  });
}

/** Run n members (4 concurrent) and return their rollouts. */
export async function runEnsemble(base: SimRequest, n = 8, sigmaFrac = 0.05, seed = 0): Promise<number[][][][][]> {
  const out: number[][][][][] = new Array(n);
  let next = 0;
  const worker = async () => {
    while (next < n) { const m = next++; out[m] = (await simulate({ ...base, perturbation: memberPerturbation(base.perturbation, seed, m, sigmaFrac) })).rollout; }
  };
  await Promise.all(Array.from({ length: Math.min(4, n) }, worker));
  return out;
}

/** Per-cell ensemble mean and spread of channel c on day d (1-based), plus P(tp > 10 mm/day) on that day. */
export function summarise(members: number[][][][][], day: number, c: number) {
  const mean = new Float32Array(N_CELLS), spread = new Float32Array(N_CELLS), pHeavy = new Float32Array(N_CELLS);
  const n = members.length;
  for (let i = 0; i < NLAT; i++) for (let j = 0; j < NLON; j++) {
    const k = i * NLON + j; let s = 0, s2 = 0, h = 0;
    for (const m of members) { const v = m[day - 1][c][i][j]; s += v; s2 += v * v; if (m[day - 1][1][i][j] > 10) h++; }
    mean[k] = s / n; spread[k] = Math.sqrt(Math.max(0, s2 / n - (s / n) ** 2)); pHeavy[k] = h / n;
  }
  return { mean, spread, pHeavy };
}
