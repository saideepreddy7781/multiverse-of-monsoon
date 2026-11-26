import { useEffect } from "react";

type Props = { day: number; setDay: (d: number) => void; steps: number; playing: boolean; setPlaying: (p: boolean) => void; startLabel: string };

export function Timeline({ day, setDay, steps, playing, setPlaying, startLabel }: Props) {
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => setDay(day >= steps ? 1 : day + 1), 700);
    return () => clearInterval(t);
  }, [playing, day, steps, setDay]);
  return (
    <div className="timeline">
      <button className="btn btn--ghost" onClick={() => setPlaying(!playing)} aria-label={playing ? "pause" : "play"}>{playing ? "❚❚" : "▶"}</button>
      <div className="timeline__track">
        {Array.from({ length: steps }, (_, k) => k + 1).map((d) => (
          <button key={d} className={`tick ${d === day ? "tick--on" : ""} ${d === 1 || d === 4 || d === 8 ? "tick--scored" : ""}`} onClick={() => setDay(d)}>
            <span>D+{d}</span>
          </button>
        ))}
      </div>
      <span className="timeline__meta">from {startLabel}</span>
    </div>
  );
}
