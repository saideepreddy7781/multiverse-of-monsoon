import type { Feature, FeatureCollection, MultiPolygon, Polygon, Position } from "geojson";
import { LAT, LON, N_CELLS, NLAT, NLON } from "../grid";

// Planar even-odd point-in-polygon (independent of ring winding order).
const inRing = (x: number, y: number, r: Position[]) => {
  let c = false;
  for (let a = 0, b = r.length - 1; a < r.length; b = a++) {
    const [xa, ya] = r[a], [xb, yb] = r[b];
    if (ya > y !== yb > y && x < ((xb - xa) * (y - ya)) / (yb - ya) + xa) c = !c;
  }
  return c;
};
const polys = (f: Feature) => {
  const g = f.geometry as Polygon | MultiPolygon;
  return g.type === "Polygon" ? [g.coordinates] : g.coordinates;
};
const inside = (x: number, y: number, f: Feature) => polys(f).some((p) => inRing(x, y, p[0]) && !p.slice(1).some((h) => inRing(x, y, h)));

/** State name -> grid-cell mask (1 = cell centre inside the state). Tiny states fall back to their nearest cell. */
export function stateMasks(geo: FeatureCollection): Map<string, Uint8Array> {
  const out = new Map<string, Uint8Array>();
  for (const f of geo.features) {
    const name = String(f.properties?.name ?? "?"); const m = out.get(name) ?? new Uint8Array(N_CELLS);
    for (let i = 0; i < NLAT; i++) for (let j = 0; j < NLON; j++) if (inside(LON[j], LAT[i], f)) m[i * NLON + j] = 1;
    if (!m.some((v) => v)) {
      const pts = polys(f).flatMap((p) => p[0]); const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length, cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
      const i = Math.min(NLAT - 1, Math.max(0, Math.round(cy - 6.5))), j = Math.min(NLON - 1, Math.max(0, Math.round(cx - 65.5)));
      m[i * NLON + j] = 1;
    }
    out.set(name, m);
  }
  return out;
}
