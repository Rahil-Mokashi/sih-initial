import React from 'react';
import { fitProjection, type Box, type LonLat } from './geo';
import coastline from './coastline.json';

const [W, H] = [108, 116];
const { project } = fitProjection(coastline.bounds as Box, W, H, -3);
const land = (coastline.rings as LonLat[][]).map((r) => `M${r.map((p) => project(p).map((n) => n.toFixed(1)).join()).join('L')}Z`).join('');

/** Small regional map, so a case in open water still has a coast to refer to. */
export const Locator: React.FC<{ at: LonLat }> = ({ at }) => {
  const [x, y] = project(at);
  const [ax, ay] = project([33.2, 35.05]);
  const [ex, ey] = project([31.2, 30.3]);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} role="img" aria-label="Where the slick is, between Cyprus and Egypt" className="border border-ink/60 rounded-sm shrink-0">
      <rect width={W} height={H} fill="var(--color-shallow)" />
      <path d={land} fill="var(--color-buff)" stroke="var(--color-ink)" strokeWidth={0.6} />
      <g fontSize={10} fill="var(--color-ink)" textAnchor="middle"><text x={ax} y={ay + 3}>Cyprus</text><text x={ex} y={ey + 3}>Egypt</text></g>
      <circle cx={x} cy={y} r={4} fill="var(--color-magenta)" stroke="var(--color-card)" strokeWidth={1.5} />
    </svg>
  );
};
