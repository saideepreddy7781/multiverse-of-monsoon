// Colour scales in DISPLAY units (°C, mm/day, m/s, hPa, kg/m²). Fixed ranges so maps are comparable across days.
type Stop = [number, [number, number, number]];

const lerp = (stops: Stop[], t: number): [number, number, number] => {
  const x = Math.min(1, Math.max(0, t));
  for (let k = 1; k < stops.length; k++) {
    if (x <= stops[k][0]) {
      const [t0, a] = stops[k - 1], [t1, b] = stops[k], u = (x - t0) / (t1 - t0 || 1);
      return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u];
    }
  }
  return stops[stops.length - 1][1];
};

// Palettes for a light page: low values are near-white so maps read as part of the page, not dark boxes.
const HEAT: Stop[] = [[0, [49, 54, 149]], [0.25, [116, 173, 209]], [0.5, [250, 248, 214]], [0.75, [253, 160, 90]], [1, [178, 24, 43]]];
const RAIN: Stop[] = [[0, [247, 249, 251]], [0.12, [205, 232, 240]], [0.38, [100, 188, 206]], [0.68, [30, 112, 176]], [1, [42, 36, 112]]];
const DIVERGE: Stop[] = [[0, [29, 78, 216]], [0.3, [147, 197, 253]], [0.5, [248, 250, 252]], [0.7, [253, 186, 116]], [1, [217, 72, 10]]];
const MOIST: Stop[] = [[0, [250, 246, 232]], [0.35, [214, 234, 190]], [0.7, [72, 170, 140]], [1, [12, 84, 96]]];
const PRESS: Stop[] = [[0, [118, 42, 131]], [0.3, [194, 165, 207]], [0.5, [247, 247, 247]], [0.7, [166, 219, 160]], [1, [27, 120, 55]]];

export type Scale = { min: number; max: number; stops: Stop[]; transform?: (v: number) => number };

export const VALUE_SCALES: Scale[] = [
  { min: -5, max: 45, stops: HEAT },
  { min: 0, max: 60, stops: RAIN, transform: Math.sqrt },
  { min: -15, max: 15, stops: DIVERGE },
  { min: -15, max: 15, stops: DIVERGE },
  { min: 990, max: 1020, stops: PRESS },
  { min: 0, max: 70, stops: MOIST },
];
export const DIFF_RANGE = [3, 20, 4, 4, 3, 8];
export const diffScale = (c: number): Scale => ({ min: -DIFF_RANGE[c], max: DIFF_RANGE[c], stops: DIVERGE });

export function colourOf(s: Scale, v: number): [number, number, number] {
  const f = s.transform ?? ((x: number) => x);
  const t = s.transform ? (f(Math.max(v, 0)) - f(Math.max(s.min, 0))) / (f(s.max) - f(Math.max(s.min, 0))) : (v - s.min) / (s.max - s.min);
  return lerp(s.stops, t);
}

export const cssGradient = (s: Scale) =>
  `linear-gradient(90deg, ${s.stops.map(([t, c]) => `rgb(${c.join(",")}) ${t * 100}%`).join(", ")})`;
