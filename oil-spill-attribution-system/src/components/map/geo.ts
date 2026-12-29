export type LonLat = [number, number];
export type Box = [west: number, south: number, east: number, north: number];

const RAD = Math.PI / 180;
const mercY = (lat: number) => Math.log(Math.tan(Math.PI / 4 + (lat * RAD) / 2)) / RAD;

export function boundsOf(points: LonLat[]): Box {
  const lons = points.map((p) => p[0]);
  const lats = points.map((p) => p[1]);
  return [Math.min(...lons), Math.min(...lats), Math.max(...lons), Math.max(...lats)];
}

/** Mercator, scaled and centred so that `box` fits inside the frame. */
export function fitProjection(box: Box, width: number, height: number, pad: number) {
  const [w, s, e, n] = box;
  const [y0, y1] = [mercY(s), mercY(n)];
  const k = Math.min((width - 2 * pad) / Math.max(e - w, 0.02), (height - 2 * pad) / Math.max(y1 - y0, 0.02));
  const cx = (w + e) / 2;
  const cy = (y0 + y1) / 2;
  const project = ([lon, lat]: LonLat): [number, number] => [width / 2 + (lon - cx) * k, height / 2 - (mercY(lat) - cy) * k];
  const lonAt = (x: number) => cx + (x - width / 2) / k;
  const latAt = (y: number) => (2 * Math.atan(Math.exp((cy - (y - height / 2) / k) * RAD)) - Math.PI / 2) / RAD;
  const midLat = latAt(height / 2);
  return {
    project,
    view: [lonAt(0), latAt(height), lonAt(width), latAt(0)] as Box,
    pxPerKm: k / (111.32 * Math.cos(midLat * RAD)),
  };
}

export function distanceKm(a: LonLat, b: LonLat): number {
  const h = Math.sin(((b[1] - a[1]) * RAD) / 2) ** 2
    + Math.cos(a[1] * RAD) * Math.cos(b[1] * RAD) * Math.sin(((b[0] - a[0]) * RAD) / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.sqrt(h));
}

/** Position on an hourly path at a fractional index. */
export function along(path: LonLat[], i: number): LonLat {
  const a = path[Math.floor(i)];
  const b = path[Math.min(Math.ceil(i), path.length - 1)];
  const t = i - Math.floor(i);
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

export function mean(points: LonLat[]): LonLat {
  return [points.reduce((s, p) => s + p[0], 0) / points.length, points.reduce((s, p) => s + p[1], 0) / points.length];
}

/** Round gridline values covering [lo, hi], about `target` of them. */
export function gridLines(lo: number, hi: number, target: number): number[] {
  const step = [0.05, 0.1, 0.25, 0.5, 1, 2].find((s) => (hi - lo) / s <= target) ?? 5;
  const out: number[] = [];
  for (let i = Math.ceil(lo / step); i * step <= hi; i++) out.push(Math.round(i * step * 100) / 100);
  return out;
}
