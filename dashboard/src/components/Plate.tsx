import { geoPath, geoTransform } from "d3-geo";
import type { FeatureCollection } from "geojson";
import { ReactNode, useEffect, useRef } from "react";
import { colourOf, Scale } from "../colour";
import { Box, cellIndex, NLAT, NLON } from "../grid";

// Plate carrée over the grid's outer edges (lon 65..101 E, lat 6..38 N): 1 grid cell = 1 square.
const CELL_PX = 14;
const W = NLON * CELL_PX, H = NLAT * CELL_PX;
const toXY = (lon: number, lat: number): [number, number] => [(lon - 65) * CELL_PX, (38 - lat) * CELL_PX];
const projection = geoTransform({ point(x, y) { const [px, py] = toXY(x, y); this.stream.point(px, py); } });

export type Outlines = { states: FeatureCollection | null; nation: FeatureCollection | null; land: FeatureCollection | null };
export type Cell = [number, number];

/** Grid cell under a pointer event, for any element laid out with the plate's aspect ratio. */
export function cellAt(e: { clientX: number; clientY: number; currentTarget: Element }): Cell | null {
  const r = e.currentTarget.getBoundingClientRect();
  return cellIndex(38 - ((e.clientY - r.top) / r.height) * NLAT, 65 + ((e.clientX - r.left) / r.width) * NLON);
}

type Props = {
  field: Float32Array | null;        // 1152 values in display units, row-major (lat S->N, lon W->E)
  scale: Scale;
  outlines: Outlines;
  boxes?: Box[];
  painted?: Set<number>;
  hover?: Cell | null;
  loading?: boolean;
  error?: string;
  empty?: ReactNode;                 // shown when there is no field and nothing is loading
  children?: ReactNode;              // extra overlays (labels, seam)
};

/** One map "plate": the field as a smooth raster, coastlines, state lines, shock boxes, painted cells and a probe marker. */
export function Plate({ field, scale, outlines, boxes = [], painted, hover, loading, error, empty, children }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const lastField = useRef<Float32Array | null>(null);

  useEffect(() => {
    const cv = ref.current; if (!cv) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = W * dpr; cv.height = H * dpr;
    const ctx = cv.getContext("2d")!; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0b0f1a"; ctx.fillRect(0, 0, W, H);
    if (field) {
      const img = new ImageData(NLON, NLAT);
      for (let i = 0; i < NLAT; i++) for (let j = 0; j < NLON; j++) {
        const [r, g, b] = colourOf(scale, field[i * NLON + j]); const p = ((NLAT - 1 - i) * NLON + j) * 4;
        img.data[p] = r; img.data[p + 1] = g; img.data[p + 2] = b; img.data[p + 3] = 255;
      }
      const tmp = document.createElement("canvas"); tmp.width = NLON; tmp.height = NLAT; tmp.getContext("2d")!.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high"; ctx.drawImage(tmp, 0, 0, W, H);
    }
    if (field && field !== lastField.current) cv.animate?.([{ opacity: 0.55 }, { opacity: 1 }], { duration: 320, easing: "ease-out" });
    lastField.current = field;
    const path = geoPath(projection, ctx);
    const stroke = (fc: FeatureCollection | null, colour: string, width: number) => {
      if (!fc) return; ctx.beginPath(); path(fc); ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.stroke();
    };
    stroke(outlines.land, "rgba(236,232,222,0.32)", 0.8);
    stroke(outlines.states, "rgba(236,232,222,0.22)", 0.5);
    stroke(outlines.nation, "rgba(252,248,238,0.9)", 1.1);
    if (painted?.size) {
      ctx.fillStyle = "rgba(240,128,40,0.42)";
      painted.forEach((n) => { const i = Math.floor(n / NLON), j = n % NLON; const [x, y] = toXY(65 + j, 7 + i); ctx.fillRect(x, y, CELL_PX, CELL_PX); });
    }
    for (const [la0, la1, lo0, lo1] of boxes) {
      const [x0, y0] = toXY(lo0, la1), [x1, y1] = toXY(lo1, la0);
      ctx.setLineDash([5, 4]); ctx.strokeStyle = "#ffb15c"; ctx.lineWidth = 1.5; ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); ctx.setLineDash([]);
    }
  }, [field, scale, outlines, boxes, painted]);

  return (
    <div className="plate">
      <canvas ref={ref} />
      {hover && (
        <span className="plate__probe" style={{ left: `${(hover[1] / NLON) * 100}%`, top: `${((NLAT - 1 - hover[0]) / NLAT) * 100}%`,
          width: `${100 / NLON}%`, height: `${100 / NLAT}%` }} />
      )}
      {children}
      {loading && <div className="plate__veil"><span className="pulse" />simulating</div>}
      {error && <div className="plate__veil plate__veil--err">{error}</div>}
      {!field && !loading && !error && <div className="plate__veil">{empty ?? "no live output"}</div>}
    </div>
  );
}
