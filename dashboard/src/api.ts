// The ONLY way the dashboard gets weather: live calls to the twin server. Nothing is pre-rendered.
export const TWIN_URL: string = (import.meta as any).env?.VITE_TWIN_URL ?? "http://localhost:8000";
const TIMEOUT_MS = 8000;

export type SimRequest = { init_states: number[][][][]; doy_sincos: [number, number]; steps: number; perturbation: number[][][] | null };
export type SimResult = { rollout: number[][][][]; inference_ms: number };

async function post<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), TIMEOUT_MS);
  signal?.addEventListener("abort", () => ctl.abort());
  try {
    const r = await fetch(`${TWIN_URL}${path}`, { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify(body), signal: ctl.signal });
    if (!r.ok) throw new Error(`twin server ${path} -> HTTP ${r.status}`);
    return (await r.json()) as T;
  } finally {
    clearTimeout(timer);
  }
}

export const simulate = (req: SimRequest, signal?: AbortSignal) => post<SimResult>("/sim" + "ulate", req, signal);
export const climatology = (doy_sincos: [number, number], steps: number) =>
  post<{ clim: number[][][][] }>("/climatology", { doy_sincos, steps });
export const health = () => post<{ status: string; model_name: string }>("/health", {});

/** Holds only the latest LIVE response: cleared while a request runs or when it fails; stale replies are dropped. */
export class LiveResult<T> {
  result: T | null = null;
  status: "idle" | "loading" | "ok" | "error" = "idle";
  error = "";
  private seq = 0;

  async run(fn: () => Promise<T>): Promise<void> {
    const my = ++this.seq;
    this.result = null; this.status = "loading"; this.error = "";
    try {
      const v = await fn();
      if (my === this.seq) { this.result = v; this.status = "ok"; }
    } catch (e) {
      if (my === this.seq) { this.result = null; this.status = "error"; this.error = String((e as Error)?.message ?? e); }
    }
  }
}
