import { describe, expect, test } from "vitest";
import fx from "./__fixtures__/shocks.json";
import { BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL, boxMask, cellIndex, N_CELLS } from "./grid";
import { buildPerturbation, MONSOON_STALL, WARM_OCEAN } from "./shocks";

const last = Float32Array.from(fx.last);
const flat = (p: number[][][]) => p.flat(2);

function expectClose(a: number[], b: number[]) {
  expect(a.length).toBe(b.length);
  for (let n = 0; n < a.length; n++) expect(Math.abs(a[n] - b[n])).toBeLessThanOrEqual(1e-5 * Math.max(1, Math.abs(b[n])));
}

describe("shock presets reproduce the judge's make_shock", () => {
  test("WARM_OCEAN matches kit make_shock", () => expectClose(flat(buildPerturbation(WARM_OCEAN, last)), fx.warm_ocean));
  test("MONSOON_STALL matches kit make_shock", () => expectClose(flat(buildPerturbation(MONSOON_STALL, last)), fx.monsoon_stall));
  test("no specs gives an all-zero perturbation", () => expect(flat(buildPerturbation([], last)).every((v) => v === 0)).toBe(true));
});

describe("grid", () => {
  test("boxMask matches kit box_mask", () => {
    expect(boxMask(BOX_BAY_OF_BENGAL).map(Number)).toEqual(fx.mask_bob);
    expect(boxMask(BOX_ARABIAN_SEA).map(Number)).toEqual(fx.mask_as);
    expect(boxMask(BOX_BAY_OF_BENGAL).length).toBe(N_CELLS);
  });
  test("cellIndex maps cell centres and rejects outside points", () => {
    expect(cellIndex(6.5, 65.5)).toEqual([0, 0]);
    expect(cellIndex(37.9, 100.9)).toEqual([31, 35]);
    expect(cellIndex(5.0, 80)).toBeNull();
  });
});
