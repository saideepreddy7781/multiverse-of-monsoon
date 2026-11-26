import { cssGradient, Scale } from "../colour";

export function Legend({ scale, unit, label }: { scale: Scale; unit: string; label: string }) {
  return (
    <div className="legend">
      <span className="legend__label">{label}</span>
      <span className="legend__bar" style={{ background: cssGradient(scale) }} />
      <span className="legend__ticks"><span>{scale.min}</span><span>{unit}</span><span>{scale.max}</span></span>
    </div>
  );
}
