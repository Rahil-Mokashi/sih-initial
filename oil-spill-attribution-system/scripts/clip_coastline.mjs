// Cuts the Eastern Mediterranean out of Natural Earth's 1:10m land outline
// (public domain, via the world-atlas npm package) and writes the small file
// the map draws. Run again only to change the area: npm run coastline
import { readFileSync, writeFileSync } from 'node:fs';
import { feature } from 'topojson-client';

const [WEST, SOUTH, EAST, NORTH] = [28, 29.5, 37, 37.5];
const topo = JSON.parse(readFileSync(new URL('../node_modules/world-atlas/land-10m.json', import.meta.url)));

// Sutherland-Hodgman: trim a ring against one side of the box at a time.
const sides = [
  [(p) => p[0] >= WEST, 0, WEST], [(p) => p[0] <= EAST, 0, EAST],
  [(p) => p[1] >= SOUTH, 1, SOUTH], [(p) => p[1] <= NORTH, 1, NORTH],
];
function clip(ring) {
  let pts = ring.slice(0, -1);
  for (const [inside, axis, edge] of sides) {
    pts = pts.flatMap((p, i) => {
      const prev = pts[(i + pts.length - 1) % pts.length];
      const out = [];
      if (inside(p) !== inside(prev)) {
        const t = (edge - prev[axis]) / (p[axis] - prev[axis]);
        out.push([prev[0] + t * (p[0] - prev[0]), prev[1] + t * (p[1] - prev[1])]);
      }
      if (inside(p)) out.push(p);
      return out;
    });
  }
  return pts.map((p) => p.map((c) => Math.round(c * 1e4) / 1e4));
}

const land = feature(topo, topo.objects.land);
const polygons = (land.features ?? [land]).flatMap((f) =>
  f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates);
const rings = polygons.flat().map(clip).filter((r) => r.length > 2);
const out = { source: 'Natural Earth 1:10m land (public domain), via world-atlas', bounds: [WEST, SOUTH, EAST, NORTH], rings };
writeFileSync(new URL('../src/components/map/coastline.json', import.meta.url), `${JSON.stringify(out)}\n`);
console.log(`${rings.length} rings, ${rings.flat().length} points`);
