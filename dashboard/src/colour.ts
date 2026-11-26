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

const HEAT: Stop[] = [[0, [26, 44, 84]], [0.3, [38, 120, 140]], [0.55, [222, 205, 150]], [0.78, [238, 140, 48]], [1, [170, 28, 40]]];
const RAIN: Stop[] = [[0, [14, 22, 38]], [0.08, [30, 64, 88]], [0.35, [28, 150, 160]], [0.65, [120, 210, 190]], [1, [245, 250, 220]]];
const DIVERGE: Stop[] = [[0, [56, 120, 220]], [0.42, [26, 40, 66]], [0.5, [16, 22, 36]], [0.58, [80, 40, 30]], [1, [255, 154, 40]]];
const MOIST: Stop[] = [[0, [40, 30, 20]], [0.4, [120, 100, 60]], [0.7, [40, 140, 130]], [1, [190, 240, 230]]];
const PRESS: Stop[] = [[0, [120, 40, 90]], [0.5, [30, 40, 70]], [1, [200, 210, 120]]];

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
