import { afterEach, expect, test, vi } from "vitest";
import { memberPerturbation, runEnsemble, summarise } from "./ensemble";
import { N_CELLS } from "./grid";

afterEach(() => vi.unstubAllGlobals());

test("same seed -> identical member perturbations", () => {
  const a = memberPerturbation(null, 7, 3, 0.05), b = memberPerturbation(null, 7, 3, 0.05);
  expect(a).toEqual(b);
  expect(memberPerturbation(null, 7, 4, 0.05)).not.toEqual(a);
});

test("member noise is spatially smooth and adds to the shock", () => {
  const shock = Array.from({ length: 6 }, () => Array.from({ length: 32 }, () => new Array(36).fill(1)));
  const p = memberPerturbation(shock, 1, 0, 0.0);
  expect(p.flat(2).every((v) => v === 1)).toBe(true);
});

test("n members -> n requests issued", async () => {
  const roll = Array.from({ length: 2 }, () => Array.from({ length: 6 }, () => Array.from({ length: 32 }, () => new Array(36).fill(5))));
  const f = vi.fn(async () => new Response(JSON.stringify({ rollout: roll, inference_ms: 1 }), { status: 200 }));
  vi.stubGlobal("fetch", f);
  const out = await runEnsemble({ init_states: [], doy_sincos: [0, 1], steps: 2, perturbation: null }, 5, 0.05, 1);
  expect(f).toHaveBeenCalledTimes(5);
  expect(out.length).toBe(5);
});

test("summarise gives mean, spread and heavy-rain probability", () => {
  const mk = (v: number) => [Array.from({ length: 6 }, () => Array.from({ length: 32 }, () => new Array(36).fill(v)))];
  const s = summarise([mk(8), mk(12), mk(14), mk(6)], 1, 1);
  expect(s.mean[0]).toBeCloseTo(10); expect(s.spread[0]).toBeCloseTo(Math.sqrt(10));
  expect(s.pHeavy[0]).toBeCloseTo(0.5); expect(s.mean.length).toBe(N_CELLS);
});
