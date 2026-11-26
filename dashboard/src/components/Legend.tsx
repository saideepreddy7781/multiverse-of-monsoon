import { cssGradient, Scale } from "../colour";

/** Colour bar with end values; diverging bars also mark the zero point. */
export function Legend({ scale, unit, diverging }: { scale: Scale; unit: string; diverging?: boolean }) {
  return (
    <div className="legend">
      <span className="legend__end">{scale.min}</span>
      <span className="legend__bar" style={{ background: cssGradient(scale) }}>{diverging && <i />}</span>
      <span className="legend__end">{scale.max}</span>
      <span className="legend__unit">{unit}</span>
    </div>
  );
}
