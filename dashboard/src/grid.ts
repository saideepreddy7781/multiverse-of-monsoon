// The judge's grid: 32 x 36 cells of 1 deg, centres lat 6.5..37.5 (S->N), lon 65.5..100.5 (W->E).
export const NLAT = 32;
export const NLON = 36;
export const NC = 6;
export const N_CELLS = NLAT * NLON;
export const LAT = Array.from({ length: NLAT }, (_, i) => 6.5 + i);
export const LON = Array.from({ length: NLON }, (_, j) => 65.5 + j);
export type Box = [number, number, number, number]; // lat_min, lat_max, lon_min, lon_max (degrees)
export const BOX_BAY_OF_BENGAL: Box = [8, 20, 82, 94];
export const BOX_ARABIAN_SEA: Box = [8, 20, 65, 75];

export const CHANNELS = [
  { key: "t2m", label: "2 m temperature", unit: "°C", offset: -273.15, scale: 1 },
  { key: "tp", label: "Rainfall", unit: "mm/day", offset: 0, scale: 1 },
  { key: "u10", label: "Zonal wind (u10)", unit: "m/s", offset: 0, scale: 1 },
  { key: "v10", label: "Meridional wind (v10)", unit: "m/s", offset: 0, scale: 1 },
  { key: "msl", label: "Sea-level pressure", unit: "hPa", offset: 0, scale: 0.01 },
  { key: "tcwv", label: "Column water vapour", unit: "kg/m²", offset: 0, scale: 1 },
] as const;

/** Flat index of (channel, i, j) in a [6, 32, 36] field stored row-major. */
export const at = (c: number, i: number, j: number) => c * N_CELLS + i * NLON + j;

/** Same semantics as the kit's box_mask: cells whose centre lies inside the closed box. */
export function boxMask([la0, la1, lo0, lo1]: Box): boolean[] {
  const m: boolean[] = [];
  for (let i = 0; i < NLAT; i++)
    for (let j = 0; j < NLON; j++) m.push(LAT[i] >= la0 && LAT[i] <= la1 && LON[j] >= lo0 && LON[j] <= lo1);
  return m;
}

/** Grid cell containing a lat/lon point, or null outside the domain. */
export function cellIndex(lat: number, lon: number): [number, number] | null {
  const i = Math.floor(lat - 6), j = Math.floor(lon - 65);
  return i >= 0 && i < NLAT && j >= 0 && j < NLON ? [i, j] : null;
}

/** Flatten a nested [..., 32, 36] JSON array into a Float32Array. */
export const flatten = (a: unknown): Float32Array => Float32Array.from((a as number[]).flat(Infinity as 1) as number[]);
