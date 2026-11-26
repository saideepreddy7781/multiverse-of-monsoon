import { CATEGORY_ORDER, ImdCategory } from "./indices";

export type StateIndex = { state: string; pct: number | null; cat: ImdCategory; heatDays: number };
export type Advisory = { state: string; kind: "drier" | "wetter" | "heat"; from: ImdCategory; to: ImdCategory;
  pctPrime: number | null; pctMulti: number | null; heatPrime: number; heatMulti: number; text: string };

// Principal kharif crops by state (Ministry of Agriculture area statistics, simplified) for advisory wording.
const KHARIF: Record<string, string> = {
  Maharashtra: "soybean and cotton", "Madhya Pradesh": "soybean", Rajasthan: "bajra and guar", Gujarat: "groundnut and cotton",
  Karnataka: "maize and tur", Telangana: "cotton and paddy", "Andhra Pradesh": "paddy", "Tamil Nadu": "paddy", Kerala: "paddy",
  Punjab: "paddy", Haryana: "paddy and cotton", "Uttar Pradesh": "paddy and sugarcane", Bihar: "paddy and maize",
  "West Bengal": "aman paddy", Odisha: "paddy", Chhattisgarh: "paddy", Jharkhand: "paddy", Assam: "sali paddy",
};
const crop = (s: string) => KHARIF[s] ?? "kharif crops";
const sev = (c: ImdCategory) => (c === "Dry season" ? 0 : Math.abs(CATEGORY_ORDER.indexOf(c) - 2));
const rank = (c: ImdCategory) => (c === "Dry season" ? 2 : CATEGORY_ORDER.indexOf(c));

/** Rule-based advisories for every state whose outlook WORSENS from the Prime timeline to the Multiverse branch. */
export function coPilot(prime: StateIndex[], multi: StateIndex[]): Advisory[] {
  const byState = new Map(multi.map((m) => [m.state, m]));
  const out: Advisory[] = [];
  for (const p of prime) {
    const m = byState.get(p.state); if (!m) continue;
    const base = { state: p.state, from: p.cat, to: m.cat, pctPrime: p.pct, pctMulti: m.pct, heatPrime: p.heatDays, heatMulti: m.heatDays };
    if (sev(m.cat) > sev(p.cat) && rank(m.cat) < 2) {
      out.push({ ...base, kind: "drier", text: `${p.state} shifts from ${p.cat} to ${m.cat} rainfall over the window: delay sowing of rain-fed ${crop(p.state)} and prioritise protective irrigation.` });
    } else if (sev(m.cat) > sev(p.cat) && rank(m.cat) > 2) {
      out.push({ ...base, kind: "wetter", text: `${p.state} shifts from ${p.cat} to ${m.cat} rainfall: waterlogging and flood risk for ${crop(p.state)}; clear field drainage and watch reservoirs.` });
    } else if (m.heatDays > p.heatDays) {
      out.push({ ...base, kind: "heat", text: `${p.state} gains ${m.heatDays - p.heatDays} heat-stress day(s) (>= 4.5 K above normal): shift outdoor work to cooler hours and irrigate standing ${crop(p.state)}.` });
    }
  }
  return out;
}
