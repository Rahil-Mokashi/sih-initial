import React, { useMemo } from 'react';
import { polygonHull } from 'd3-polygon';
import type { CaseTracks, VesselLead } from '../../types';
import { along, boundsOf, fitProjection, gridLines, mean, type LonLat } from './geo';
import coastline from './coastline.json';

/** Dash and shape differ as well as colour, so the two sources stay apart in print. */
export const SOURCE_STYLE: Record<string, { color: string; dash?: string }> = {
  ERA5: { color: 'var(--color-era5)' },
  'NCEP/NCAR': { color: 'var(--color-ncep)', dash: '5 3' },
};
const styleOf = (name: string) => SOURCE_STYLE[name] ?? { color: 'var(--color-ink)' };

const toPath = (pts: [number, number][], close = false) =>
  `M${pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join('L')}${close ? 'Z' : ''}`;

interface DriftChartProps {
  tracks: CaseTracks;
  leads: VesselLead[];
  demo: boolean;
  /** Hours from the image; negative is before it. */
  hour: number;
  showAllLeads: boolean;
  width: number;
  height: number;
  selectedId: string | null;
  onSelect: (v: VesselLead) => void;
}

export const DriftChart: React.FC<DriftChartProps> = ({ tracks, leads, demo, hour, showAllLeads, width, height, selectedId, onSelect }) => {
  const leadPos = (v: VesselLead): LonLat => [v.coordinates[1], v.coordinates[0]];

  // Everything that does not move with the slider.
  const base = useMemo(() => {
    const pts = tracks.sources.flatMap((s) => s.paths.flat());
    // The close view still takes in the top leads, so they can be compared.
    const framed = showAllLeads ? leads : leads.slice(0, 3);
    const proj = fitProjection(boundsOf([...pts, ...framed.map(leadPos)]), width, height, Math.min(56, width * 0.13));
    const [w, s, e, n] = proj.view;
    const land = (coastline.rings as LonLat[][]).map((r) => toPath(r.map(proj.project), true)).join('');
    const paths = tracks.sources.map((src) => ({
      name: src.name,
      d: src.paths.map((p) => toPath(p.map(proj.project))).join(''),
    }));
    const kmStep = [1, 2, 5, 10, 20, 50, 100].filter((k) => k * proj.pxPerKm < width * 0.28).pop() ?? 1;
    return { ...proj, land, paths, kmStep, lons: gridLines(w, e, width < 500 ? 4 : 7), lats: gridLines(s, n, 6) };
  }, [tracks, leads, showAllLeads, width, height]);

  const { project, view } = base;
  const index = hour + tracks.hoursBack;
  const clouds = tracks.sources.map((s) => {
    const now = s.paths.map((p) => project(along(p, index)));
    return { name: s.name, now, hull: polygonHull(now), centre: mean(now) };
  });

  const shownAt = Date.parse(tracks.imageTime) + hour * 3600e3;
  const inFrame = ([x, y]: [number, number]) => x > 4 && x < width - 4 && y > 4 && y < height - 4;
  const marks = leads.map((v) => ({ v, at: project(leadPos(v)) })).filter((m) => inFrame(m.at));

  const slick = tracks.slickBox;
  const slickAt = slick && project([(slick[0] + slick[2]) / 2, (slick[1] + slick[3]) / 2]);

  // Label the selected lead and as many others as fit, best rank first.
  const taken: [number, number, number, number][] = slickAt ? [[slickAt[0] - 44, slickAt[1] - 28, slickAt[0] + 44, slickAt[1] + 11]] : [];
  const labels = [...marks]
    .sort((a, b) => Number(b.v.id === selectedId) - Number(a.v.id === selectedId) || a.v.rank - b.v.rank)
    .flatMap(({ v, at: [x, y] }) => {
      const text = `${v.rank}. ${v.name}`;
      const w = text.length * 6.7 + 4;
      const left = x + 14 + w > width;
      const x0 = left ? x - 14 - w : x + 14;
      const box: [number, number, number, number] = [x0, y - 9, x0 + w, y + 9];
      if (x0 < 0 || taken.some((t) => box[0] < t[2] && box[2] > t[0] && box[1] < t[3] && box[3] > t[1])) return [];
      taken.push(box);
      return [{ id: v.id, text, x: left ? x - 13 : x + 13, y, anchor: left ? 'end' as const : 'start' as const }];
    });

  const degree = (v: number, pos: string, neg: string) => `${Math.abs(v)}°${v < 0 ? neg : pos}`;

  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="block select-none" role="group" aria-label="Drift map. The same leads are listed in the table below.">
      <rect width={width} height={height} fill="var(--color-shallow)" />
      <path d={base.land} fill="var(--color-buff)" stroke="var(--color-ink)" strokeWidth={0.8} strokeLinejoin="round" data-layer="coast" />

      <g stroke="var(--color-ink)" strokeOpacity={0.14} aria-hidden>
        {base.lons.map((l) => { const x = project([l, view[1]])[0]; return <line key={l} x1={x} x2={x} y1={0} y2={height} />; })}
        {base.lats.map((l) => { const y = project([view[0], l])[1]; return <line key={l} y1={y} y2={y} x1={0} x2={width} />; })}
      </g>
      <g className="num" fontSize={11} fill="var(--color-muted)" aria-hidden>
        {base.lons.map((l) => <text key={l} x={project([l, view[1]])[0] + 3} y={12}>{degree(l, 'E', 'W')}</text>)}
        {base.lats.map((l) => { const y = project([view[0], l])[1]; return y > 24 && <text key={l} x={4} y={y - 3}>{degree(l, 'N', 'S')}</text>; })}
      </g>

      <g fill="none" data-layer="tracks" aria-hidden>
        {base.paths.map((p) => <path key={p.name} d={p.d} stroke={styleOf(p.name).color} strokeWidth={0.8} strokeOpacity={0.22} />)}
      </g>

      {clouds.map((c) => {
        const { color, dash } = styleOf(c.name);
        return (
          <g key={c.name} data-cloud={c.name} aria-hidden>
            {c.hull && <path d={toPath(c.hull, true)} fill={color} fillOpacity={0.14} stroke={color} strokeWidth={1.5} strokeDasharray={dash} strokeLinejoin="round" />}
            {c.now.map(([x, y], i) => dash
              ? <rect key={i} x={x - 1.8} y={y - 1.8} width={3.6} height={3.6} fill={color} />
              : <circle key={i} cx={x} cy={y} r={2} fill={color} />)}
          </g>
        );
      })}

      {slick && slickAt && (
        <g aria-hidden>
          <path d={toPath([[slick[0], slick[1]], [slick[2], slick[1]], [slick[2], slick[3]], [slick[0], slick[3]]].map((p) => project(p as LonLat)), true)} fill="var(--color-ink)" />
          <circle cx={slickAt[0]} cy={slickAt[1]} r={11} fill="none" stroke="var(--color-ink)" strokeWidth={1.5} />
          <text x={slickAt[0]} y={slickAt[1] - 17} textAnchor="middle" fontSize={12} fontWeight={600} fill="var(--color-ink)" stroke="var(--color-shallow)" strokeWidth={3} paintOrder="stroke">Slick in image</text>
        </g>
      )}

      {/* One recorded position per lead. Solid while its record covers the time
          shown. No line joins them to anything: there is no route data. */}
      {[...marks].reverse().map(({ v, at: [x, y] }) => {
        const r = v.rank <= 3 ? 8 : v.rank <= 8 ? 6 : 5;
        const present = !!v.entryTimestamp && !!v.exitTimestamp && Date.parse(v.entryTimestamp) <= shownAt && shownAt <= Date.parse(v.exitTimestamp);
        const selected = v.id === selectedId;
        return (
          <g
            key={v.id} role="button" tabIndex={0} aria-pressed={selected}
            aria-label={`Lead ${v.rank}, ${v.name}${demo ? ', fictional' : ''}, ${v.distFromOriginKm.toFixed(1)} km from the origin`}
            onClick={() => onSelect(v)}
            onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(v); } }}
            className="cursor-pointer" transform={`translate(${x.toFixed(1)} ${y.toFixed(1)})`} data-lead={v.id}
          >
            <circle r={14} fill="transparent" />
            {selected && <circle r={r + 6} fill="none" stroke="var(--color-magenta)" strokeWidth={2} />}
            <path d={`M0,${-r}L${r},0L0,${r}L${-r},0Z`} fill={present ? 'var(--color-magenta)' : 'var(--color-card)'} stroke="var(--color-magenta)" strokeWidth={2} strokeDasharray={demo ? '3 1.5' : undefined} />
          </g>
        );
      })}
      <g fontSize={12} fontWeight={600} fill="var(--color-magenta-dark)" stroke="var(--color-shallow)" strokeWidth={3} paintOrder="stroke" pointerEvents="none" aria-hidden>
        {labels.map((l) => <text key={l.id} x={l.x} y={l.y + 4} textAnchor={l.anchor}>{l.text}</text>)}
      </g>

      <g transform={`translate(${width - base.kmStep * base.pxPerKm - 14} ${height - 14})`} aria-hidden>
        <path d={`M0,-5V0H${base.kmStep * base.pxPerKm}V-5`} fill="none" stroke="var(--color-ink)" strokeWidth={1.5} />
        <text x={(base.kmStep * base.pxPerKm) / 2} y={-7} textAnchor="middle" className="num" fontSize={11} fill="var(--color-ink)">{base.kmStep} km</text>
      </g>
    </svg>
  );
};
