// Impact indices computed from LIVE twin output. Daily fields are Float32Array(1152) in physical units.
export type ImdCategory = "Large Excess" | "Excess" | "Normal" | "Deficient" | "Large Deficient" | "Dry season";
export const CATEGORY_ORDER: ImdCategory[] = ["Large Deficient", "Deficient", "Normal", "Excess", "Large Excess"];

const maskMean = (f: Float32Array, m: Uint8Array) => {
  let s = 0, n = 0;
  for (let k = 0; k < f.length; k++) if (m[k]) { s += f[k]; n++; }
  return n ? s / n : 0;
};

/** Rainfall departure from normal (%) over the rollout window, IMD-style. null when the normal is < 1 mm in total. */
export function rainDeparturePct(tp: Float32Array[], climTp: Float32Array[], mask: Uint8Array): number | null {
  const a = tp.reduce((s, d) => s + maskMean(d, mask), 0), c = climTp.reduce((s, d) => s + maskMean(d, mask), 0);
  return c < 1 ? null : ((a - c) / c) * 100;
}

/** IMD departure bands: >= +60 Large Excess, +20..+59 Excess, -19..+19 Normal, -20..-59 Deficient, <= -60 Large Deficient. */
export function imdCategory(pct: number | null): ImdCategory {
  if (pct === null) return "Dry season";
  if (pct >= 60) return "Large Excess";
  if (pct >= 20) return "Excess";
  if (pct > -20) return "Normal";
  if (pct > -60) return "Deficient";
  return "Large Deficient";
}

/** Days whose state-mean 2 m temperature is >= 4.5 K above normal (IMD heatwave departure criterion, on daily means). */
export function heatStressDays(t2m: Float32Array[], climT2m: Float32Array[], mask: Uint8Array): number {
  return t2m.filter((d, k) => maskMean(d, mask) - maskMean(climT2m[k], mask) >= 4.5).length;
}
