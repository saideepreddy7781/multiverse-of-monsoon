"""Filter + Douglas-Peucker simplify Natural Earth GeoJSON. Usage: simplify_geo.py SRC DST FIELD VALUE|* NAMEFIELD TOL [bbox]"""
import json, sys
import numpy as np

def rdp(pts, tol):
    if len(pts) < 3: return pts
    a, b = pts[0], pts[-1]; ab = b - a; n = np.hypot(*ab)
    d = np.abs(np.cross(ab, pts - a)) / n if n > 0 else np.hypot(*(pts - a).T)
    k = int(np.argmax(d))
    if d[k] > tol:
        return np.vstack([rdp(pts[:k + 1], tol)[:-1], rdp(pts[k:], tol)])
    return np.vstack([a, b])

def ring(r, tol):
    p = np.asarray(r, float)
    s = rdp(p, tol)
    if len(s) < 4: return None
    return np.round(s, 2).tolist()

def geom(g, tol):
    polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
    out = []
    for poly in polys:
        rings = [ring(r, tol) for r in poly]
        if rings[0] is not None: out.append([r for r in rings if r is not None])
    return {"type": "MultiPolygon", "coordinates": out} if out else None

src, dst, field, value, namef, tol = sys.argv[1:7]; tol = float(tol)
bbox = list(map(float, sys.argv[7].split(","))) if len(sys.argv) > 7 else None
fc = json.load(open(src)); feats = []
for f in fc["features"]:
    if value != "*" and f["properties"].get(field) != value: continue
    if bbox:
        xs = [c for poly in ([f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"]) for r in poly for c in r]
        a = np.asarray(xs)
        if a[:, 0].max() < bbox[0] or a[:, 0].min() > bbox[2] or a[:, 1].max() < bbox[1] or a[:, 1].min() > bbox[3]: continue
    g = geom(f["geometry"], tol)
    if g: feats.append({"type": "Feature", "properties": {"name": f["properties"].get(namef)}, "geometry": g})
json.dump({"type": "FeatureCollection", "features": feats}, open(dst, "w"), separators=(",", ":"))
print(dst, len(feats), "features")
