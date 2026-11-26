import { useEffect } from "react";

type Props = { day: number; setDay: (d: number) => void; steps: number; playing: boolean; setPlaying: (p: boolean) => void; dateOf: (d: number) => string };
const JUDGED = new Set([1, 4, 8]);

/** Day scrubber: D+1..D+10 with real dates; the grader's scored leads are marked. Arrow keys step through days (App). */
export function Timeline({ day, setDay, steps, playing, setPlaying, dateOf }: Props) {
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => setDay(day >= steps ? 1 : day + 1), 800);
    return () => clearInterval(t);
  }, [playing, day, steps, setDay]);
  return (
    <div className="timeline">
      <button className="timeline__play" onClick={() => setPlaying(!playing)} aria-label={playing ? "pause" : "play"}>{playing ? "❚❚" : "▶"}</button>
      <div className="timeline__track" role="tablist" aria-label="forecast day">
        <span className="timeline__fill" style={{ width: `${((day - 0.5) / steps) * 100}%` }} />
        {Array.from({ length: steps }, (_, k) => k + 1).map((d) => (
          <button key={d} role="tab" aria-selected={d === day} className={`tick ${d <= day ? "is-past" : ""} ${d === day ? "is-on" : ""}`} onClick={() => { setPlaying(false); setDay(d); }}>
            <b>D+{d}</b><span>{dateOf(d)}</span>{JUDGED.has(d) && <i title="lead scored by the grader" />}
          </button>
        ))}
      </div>
      <span className="timeline__hint">← → to step</span>
    </div>
  );
}
