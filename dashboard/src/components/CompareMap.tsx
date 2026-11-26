import { ReactNode, useRef, useState } from "react";
import { Scale } from "../colour";
import { Box, NLAT, NLON } from "../grid";
import { Cell, cellAt, Outlines, Plate } from "./Plate";

type Props = {
  left: Float32Array | null; right: Float32Array | null; scale: Scale; outlines: Outlines;
  leftLabel: string; leftSub: string; rightLabel: string; rightSub: string;
  boxes: Box[]; painted: Set<number>; hover: Cell | null; setHover: (c: Cell | null) => void;
  onPaint?: (cells: Cell[]) => void; brush: number; loading: boolean; leftLoading: boolean; error?: string;
  probe?: ReactNode; pulse?: { key: number; points: [number, number][] };   // points in % of the plate
};

/** The hero map: Timeline Prime and the Multiverse stacked on one plate, split by a draggable seam. */
export function CompareMap(p: Props) {
  const [seam, setSeam] = useState(50);
  const mode = useRef<"seam" | "paint" | null>(null);

  const paint = (c: Cell | null) => {
    if (!c || !p.onPaint) return;
    const cells: Cell[] = [];
    for (let di = -p.brush + 1; di < p.brush; di++) for (let dj = -p.brush + 1; dj < p.brush; dj++) cells.push([c[0] + di, c[1] + dj]);
    p.onPaint(cells);
  };
  const seamTo = (e: React.PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    setSeam(Math.min(100, Math.max(0, ((e.clientX - r.left) / r.width) * 100)));
  };

  return (
    <div className={`compare ${p.onPaint ? "compare--paint" : ""}`}
      onPointerDown={(e) => {
        const onSeam = (e.target as HTMLElement).closest(".seam");
        mode.current = onSeam ? "seam" : p.onPaint ? "paint" : null;
        if (mode.current) e.currentTarget.setPointerCapture(e.pointerId);
        if (mode.current === "paint") paint(cellAt(e));
        else if (!mode.current) p.setHover(cellAt(e));             // tap-to-read on touch screens
      }}
      onPointerMove={(e) => {
        const c = cellAt(e); p.setHover(c);
        if (mode.current === "seam") seamTo(e);
        else if (mode.current === "paint") paint(c);
      }}
      onPointerUp={() => (mode.current = null)}
      onPointerLeave={(e) => { if (!mode.current && e.pointerType === "mouse") p.setHover(null); }}>
      {/* while painting, show the brush on the Prime side too, or strokes left of the seam would be invisible */}
      <Plate field={p.left} scale={p.scale} outlines={p.outlines} hover={p.hover} loading={p.leftLoading} error={p.error} painted={p.onPaint ? p.painted : undefined} />
      <div className="compare__right" style={{ clipPath: `inset(0 0 0 ${seam}%)` }}>
        <Plate field={p.right} scale={p.scale} outlines={p.outlines} boxes={p.boxes} painted={p.painted} hover={p.hover} loading={p.loading} error={p.error} />
      </div>
      <span className="tag tag--left" style={{ opacity: seam < 12 ? 0 : 1 }}>{p.leftLabel}{p.leftSub && <i>{p.leftSub}</i>}</span>
      <span className="tag tag--right" style={{ opacity: seam > 88 ? 0 : 1 }}>{p.rightLabel}{p.rightSub && <i>{p.rightSub}</i>}</span>
      {p.pulse && p.pulse.points.map(([x, y], n) => <span key={`${p.pulse!.key}-${n}`} className="pulse-ring" style={{ left: `${x}%`, top: `${y}%` }} />)}
      {p.hover && p.probe && (
        <div className={`chip ${p.hover[1] > NLON * 0.62 ? "chip--flip" : ""}`}
          style={{ left: `${((p.hover[1] + (p.hover[1] > NLON * 0.62 ? 0 : 1)) / NLON) * 100}%`, top: `${((NLAT - 0.5 - p.hover[0]) / NLAT) * 100}%` }}>{p.probe}</div>
      )}
      <div className="seam" style={{ left: `${seam}%` }} role="slider" tabIndex={0} aria-label="Compare Timeline Prime and Multiverse" title="Drag to compare"
        aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(seam)}
        onKeyDown={(e) => { if (e.key === "ArrowLeft") setSeam(Math.max(0, seam - 5)); if (e.key === "ArrowRight") setSeam(Math.min(100, seam + 5)); }}>
        <span className="seam__grip"><i /><i /></span>
      </div>
    </div>
  );
}
