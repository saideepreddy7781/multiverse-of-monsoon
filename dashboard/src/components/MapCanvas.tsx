import { geoPath, geoTransform } from "d3-geo";
import type { FeatureCollection } from "geojson";
import { useEffect, useRef } from "react";
import { colourOf, Scale } from "../colour";
import { Box, cellIndex, NLAT, NLON } from "../grid";

export const CELL_PX = 13;
const W = NLON * CELL_PX, H = NLAT * CELL_PX;
// Plate carrée over the grid's outer edges (lon 65..101 E, lat 6..38 N): 1 grid cell = 1 square.
const toXY = (lon: number, lat: number): [number, number] => [(lon - 65) * CELL_PX, (38 - lat) * CELL_PX];
const projection = geoTransform({ point(x, y) { const [px, py] = toXY(x, y); this.stream.point(px, py); } });

export type Outlines = { states: FeatureCollection | null; nation: FeatureCollection | null; land: FeatureCollection | null };

type Props = {
  field: Float32Array | null;          // 1152 values in display units, row-major (lat S->N, lon W->E)
  scale: Scale;
  outlines: Outlines;
  title: string;
  subtitle?: string;
  boxes?: Box[];
  painted?: Set<number>;
  onPaint?: (cells: [number, number][]) => void;
  brush?: number;
  loading?: boolean;
  error?: string;
  accent?: boolean;
};

export function MapCanvas({ field, scale, outlines, title, subtitle, boxes = [], painted, onPaint, brush = 1, loading, error, accent }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const dragging = useRef(false);

  useEffect(() => {
    const cv = ref.current; if (!cv) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = W * dpr; cv.height = H * dpr;
    const ctx = cv.getContext("2d")!; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0b1220"; ctx.fillRect(0, 0, W, H);
    if (field) {
      const img = new ImageData(NLON, NLAT);
      for (let i = 0; i < NLAT; i++) for (let j = 0; j < NLON; j++) {
        const [r, g, b] = colourOf(scale, field[i * NLON + j]); const p = ((NLAT - 1 - i) * NLON + j) * 4;
        img.data[p] = r; img.data[p + 1] = g; img.data[p + 2] = b; img.data[p + 3] = 255;
      }
      const tmp = document.createElement("canvas"); tmp.width = NLON; tmp.height = NLAT; tmp.getContext("2d")!.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high"; ctx.drawImage(tmp, 0, 0, W, H);
    }
    const path = geoPath(projection, ctx);
    const stroke = (fc: FeatureCollection | null, colour: string, width: number) => {
      if (!fc) return; ctx.beginPath(); path(fc); ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.stroke();
    };
    stroke(outlines.land, "rgba(230,236,245,0.35)", 0.8);
    stroke(outlines.states, "rgba(240,244,250,0.28)", 0.5);
    stroke(outlines.nation, "rgba(255,246,230,0.85)", 1.1);
    if (painted) {
      ctx.fillStyle = "rgba(255,153,51,0.35)";
      painted.forEach((n) => { const i = Math.floor(n / NLON), j = n % NLON; const [x, y] = toXY(65 + j, 7 + i); ctx.fillRect(x, y, CELL_PX, CELL_PX); });
    }
    for (const [la0, la1, lo0, lo1] of boxes) {
      const [x0, y0] = toXY(lo0, la1), [x1, y1] = toXY(lo1, la0);
      ctx.setLineDash([4, 3]); ctx.strokeStyle = "#ff9933"; ctx.lineWidth = 1.4; ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); ctx.setLineDash([]);
    }
  }, [field, scale, outlines, boxes, painted]);

  const paintAt = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!onPaint) return;
    const r = e.currentTarget.getBoundingClientRect();
    const lon = 65 + ((e.clientX - r.left) / r.width) * NLON, lat = 38 - ((e.clientY - r.top) / r.height) * NLAT;
    const c = cellIndex(lat, lon); if (!c) return;
    const cells: [number, number][] = [];
    for (let di = -brush + 1; di < brush; di++) for (let dj = -brush + 1; dj < brush; dj++) cells.push([c[0] + di, c[1] + dj]);
    onPaint(cells);
  };

  return (
    <figure className={`map ${accent ? "map--accent" : ""} ${onPaint ? "map--paint" : ""}`}>
      <figcaption><span className="map__title">{title}</span>{subtitle && <span className="map__sub">{subtitle}</span>}</figcaption>
      <div className="map__frame">
        <canvas ref={ref} style={{ width: "100%", aspectRatio: `${W} / ${H}` }}
          onPointerDown={(e) => { dragging.current = true; paintAt(e); }} onPointerMove={(e) => dragging.current && paintAt(e)}
          onPointerUp={() => (dragging.current = false)} onPointerLeave={() => (dragging.current = false)} />
        {loading && <div className="map__veil"><span className="pulse" />simulating…</div>}
        {error && <div className="map__veil map__veil--err">{error}</div>}
        {!field && !loading && !error && <div className="map__veil">no live output</div>}
      </div>
    </figure>
  );
}
