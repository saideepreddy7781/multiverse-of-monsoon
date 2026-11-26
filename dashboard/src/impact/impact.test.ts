import { readFileSync } from "node:fs";
import type { FeatureCollection } from "geojson";
import { describe, expect, test } from "vitest";
import { N_CELLS, NLON } from "../grid";
import { coPilot, StateIndex } from "./coPilot";
import { heatStressDays, imdCategory, rainDeparturePct } from "./indices";
import { stateMasks } from "./stateMasks";

const geo = JSON.parse(readFileSync(new URL("../../public/geo/india_states.geojson", import.meta.url), "utf8")) as FeatureCollection;
const full = (v: number) => new Float32Array(N_CELLS).fill(v);
const all = new Uint8Array(N_CELLS).fill(1);

describe("IMD rainfall categories", () => {
  test("imdCategory boundaries", () => {
    expect(imdCategory(60)).toBe("Large Excess");
    expect(imdCategory(59.9)).toBe("Excess");
    expect(imdCategory(20)).toBe("Excess");
    expect(imdCategory(19)).toBe("Normal");
    expect(imdCategory(-19.9)).toBe("Normal");
    expect(imdCategory(-20)).toBe("Deficient");
    expect(imdCategory(-59.9)).toBe("Deficient");
    expect(imdCategory(-60)).toBe("Large Deficient");
    expect(imdCategory(null)).toBe("Dry season");
  });
});

describe("indices", () => {
  test("rainDeparturePct zero when equal to clim", () => {
    expect(rainDeparturePct([full(5), full(7)], [full(5), full(7)], all)).toBeCloseTo(0);
  });
  test("rainDeparturePct -50 when half the normal rain falls", () => {
    expect(rainDeparturePct([full(2), full(3)], [full(4), full(6)], all)).toBeCloseTo(-50);
  });
  test("rainDeparturePct null when the normal is (near) zero", () => {
    expect(rainDeparturePct([full(0.01)], [full(0.05)], all)).toBeNull();
  });
  test("heatStressDays counts only >=4.5K days", () => {
    const clim = [full(300), full(300), full(300)];
    expect(heatStressDays([full(304.4), full(304.5), full(306)], clim, all)).toBe(2);
  });
});

describe("state masks", () => {
  const masks = stateMasks(geo);
  test("stateMasks: Kerala contains the cell at (10.5, 76.5)", () => {
    const k = masks.get("Kerala")!; expect(k).toBeDefined();
    expect(k[(10.5 - 6.5) * NLON + (76.5 - 65.5)]).toBe(1);
  });
  test("every state gets at least one cell", () => {
    for (const [name, m] of masks) expect(m.reduce((a, b) => a + b, 0), name).toBeGreaterThan(0);
  });
  test("Rajasthan does not contain a Bay of Bengal cell", () => {
    expect(masks.get("Rajasthan")![(15.5 - 6.5) * NLON + (88.5 - 65.5)]).toBe(0);
  });
});

describe("co-pilot", () => {
  const s = (state: string, pct: number | null, heat = 0): StateIndex => ({ state, pct, cat: imdCategory(pct), heatDays: heat });
  test("coPilot flags worsening only", () => {
    const prime = [s("Maharashtra", -5), s("Kerala", 30), s("Bihar", -30), s("Punjab", 0, 0)];
    const multi = [s("Maharashtra", -35), s("Kerala", 5), s("Bihar", -30), s("Punjab", 0, 3)];
    const adv = coPilot(prime, multi);
    expect(adv.map((a) => a.state).sort()).toEqual(["Maharashtra", "Punjab"]);
    expect(adv.find((a) => a.state === "Maharashtra")!.kind).toBe("drier");
    expect(adv.find((a) => a.state === "Punjab")!.kind).toBe("heat");
    expect(adv.find((a) => a.state === "Maharashtra")!.text).toMatch(/Normal.*Deficient/);
  });
  test("identical branches give no advisories", () => {
    const p = [s("Odisha", 10, 1)];
    expect(coPilot(p, p)).toEqual([]);
  });
});
