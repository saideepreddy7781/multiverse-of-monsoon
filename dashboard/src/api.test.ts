import { afterEach, expect, test, vi } from "vitest";
import { LiveResult, simulate } from "./api";

afterEach(() => vi.unstubAllGlobals());

const req = { init_states: [], doy_sincos: [0, 1] as [number, number], steps: 10, perturbation: null };

test("simulateClient rejects on non-200 and clears result", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => new Response("boom", { status: 500 })));
  await expect(simulate(req)).rejects.toThrow(/500/);
  const live = new LiveResult<number>();
  live.result = 42;
  await live.run(async () => { throw new Error("down"); });
  expect(live.result).toBeNull();
  expect(live.status).toBe("error");
  expect(live.error).toMatch(/down/);
});

test("LiveResult clears the previous result while a request is in flight", async () => {
  const live = new LiveResult<number>();
  live.result = 1;
  let seen: number | null = -1;
  await live.run(async () => { seen = live.result; return 2; });
  expect(seen).toBeNull();
  expect(live.result).toBe(2);
  expect(live.status).toBe("ok");
});

test("an older request finishing late never overwrites a newer one", async () => {
  const live = new LiveResult<string>();
  let release!: () => void;
  const slow = live.run(() => new Promise<string>((r) => { release = () => r("old"); }));
  await live.run(async () => "new");
  release(); await slow;
  expect(live.result).toBe("new");
});
