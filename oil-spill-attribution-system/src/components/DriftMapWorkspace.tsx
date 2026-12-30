import React, { useEffect, useRef, useState } from 'react';
import { Pause, Play } from 'lucide-react';
import type { CaseRecord, CaseTracks, VesselLead } from '../types';
import { fetchTracks } from '../lib/api';
import { fmtTime } from '../lib/format';
import { useFetch } from '../lib/useFetch';
import { DriftChart, SOURCE_STYLE } from './map/DriftChart';
import { Locator } from './map/Locator';
import { along, distanceKm, mean, type LonLat } from './map/geo';

interface DriftMapWorkspaceProps {
  currentCase: CaseRecord;
  selectedId: string | null;
  onSelectVessel: (vessel: VesselLead) => void;
  onOpenDossier: (vessel: VesselLead) => void;
}

const HOURS_PER_SECOND = 6;

function relativeHour(h: number): string {
  if (h === 0) return 'When the image was taken';
  return `${Math.abs(h)} h ${h < 0 ? 'before' : 'after'} the image`;
}

/** The picture in words, for anyone not reading the map. */
function describe(t: CaseTracks, slick: LonLat, hour: number): string {
  const centres = t.sources.map((s) => mean(s.paths.map((p) => along(p, hour + t.hoursBack))));
  const from = `${t.sources[0].name} cloud centre ${distanceKm(slick, centres[0]).toFixed(1)} km from the slick`;
  return centres.length > 1 ? `${from}, ${distanceKm(centres[0], centres[1]).toFixed(1)} km from the ${t.sources[1].name} centre` : from;
}

export const DriftMapWorkspace: React.FC<DriftMapWorkspaceProps> = ({ currentCase: c, selectedId, onSelectVessel, onOpenDossier }) => {
  const { data: tracks, error } = useFetch(() => fetchTracks(c.id), c.id);
  const [hour, setHour] = useState(-c.hoursBack);
  const [playing, setPlaying] = useState(false);
  const [showAllLeads, setShowAllLeads] = useState(false);
  const frame = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState<[number, number] | null>(null);

  useEffect(() => {
    const el = frame.current!;
    const watch = new ResizeObserver(() => setSize([el.clientWidth, el.clientHeight]));
    watch.observe(el);
    return () => watch.disconnect();
  }, []);

  const end = tracks?.hoursForward ?? 0;
  useEffect(() => {
    if (!playing) return;
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let last = performance.now();
    let id = 0;
    const tick = (now: number) => {
      // The first frame's timestamp can be earlier than `last`.
      const step = Math.max(0, ((now - last) / 1000) * HOURS_PER_SECOND);
      // With reduced motion, jump three hours at a time instead of gliding.
      if (!still || step >= 3) {
        last = now;
        setHour((h) => Math.min(end, still ? Math.round(h) + 3 : h + step));
      }
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, end]);
  useEffect(() => { if (playing && hour >= end) setPlaying(false); }, [playing, hour, end]);

  const whole = Math.round(hour);
  const selected = c.rankedCandidates.find((v) => v.id === selectedId);
  const slick: LonLat = [c.coordinates.lng, c.coordinates.lat];
  const demo = c.dataMode === 'demo';
  const play = () => {
    if (!playing && hour >= end) setHour(-c.hoursBack);
    setPlaying(!playing);
  };

  return (
    <section className="card flex-1 min-w-0 flex flex-col overflow-hidden" aria-labelledby="map-title">
      <div className="px-4 py-3 flex flex-wrap items-center justify-between gap-2">
        <h2 id="map-title" className="font-serif text-xl font-semibold">Drift map</h2>
        <div role="group" aria-label="Map area" className="flex rounded-md border border-rule overflow-hidden text-sm">
          {[['Drift area', false], ['All leads', true]].map(([label, value]) => (
            <button
              key={String(label)} aria-pressed={showAllLeads === value} onClick={() => setShowAllLeads(value as boolean)}
              className={`min-h-10 px-3 ${showAllLeads === value ? 'bg-ink text-white font-semibold' : 'hover:bg-paper'}`}
            >{label}</button>
          ))}
        </div>
      </div>

      <div ref={frame} className="relative grow h-[380px] sm:h-[460px] lg:h-auto lg:min-h-[460px] border-y border-ink/60 bg-shallow overflow-hidden">
        <div className="absolute inset-0">
          {error && <p className="p-4 text-sm">{error}</p>}
          {!tracks && !error && <p className="p-4 text-sm text-muted">Loading tracks…</p>}
          {tracks && size && (
            <DriftChart
              tracks={tracks} leads={c.rankedCandidates} demo={demo} hour={hour} showAllLeads={showAllLeads}
              width={size[0]} height={size[1]} selectedId={selectedId} onSelect={onSelectVessel}
            />
          )}
        </div>
      </div>

      <div className="px-4 py-3 space-y-3">
        <div className="flex items-center gap-3">
          <button onClick={play} disabled={!tracks} className="btn-primary w-11 px-0 shrink-0" aria-label={playing ? 'Pause' : 'Play drift'}>
            {playing ? <Pause className="w-4 h-4" aria-hidden /> : <Play className="w-4 h-4" aria-hidden />}
          </button>
          <div className="grow min-w-0">
            <input
              type="range" min={-c.hoursBack} max={end} step={1} value={whole} disabled={!tracks}
              onChange={(e) => { setPlaying(false); setHour(Number(e.target.value)); }}
              aria-label="Hours from the image" aria-valuetext={relativeHour(whole)}
              className="w-full h-6 accent-ink"
            />
            <div className="label flex justify-between">
              <span>Assumed release</span>
              <span>Image</span>
              <span>{end > 0 ? `${end} h forecast` : ''}</span>
            </div>
          </div>
        </div>
        {tracks && (
          <p className="text-sm">
            <strong>{relativeHour(whole)}</strong>, {fmtTime(new Date(Date.parse(tracks.imageTime) + whole * 3600e3).toISOString())}.
            {' '}{describe(tracks, slick, whole)}.
          </p>
        )}
        {selected && (
          <p className="text-sm flex flex-wrap items-center gap-x-3 gap-y-2 bg-magenta-wash rounded-md px-3 py-2">
            <span><strong>{selected.rank}. {selected.name}</strong>, {selected.distFromOriginKm.toFixed(1)} km from the origin</span>
            <button onClick={() => onOpenDossier(selected)} className="btn-quiet">Open vessel file</button>
          </p>
        )}
        <div className="flex flex-wrap sm:flex-nowrap items-end justify-between gap-4">
        <div className="space-y-2">
        <ul className="label flex flex-wrap gap-x-4 gap-y-1">
          {tracks?.sources.map((s) => (
            <li key={s.name} className="flex items-center gap-1.5">
              <svg width="22" height="10" aria-hidden><line x1="0" x2="22" y1="5" y2="5" stroke={SOURCE_STYLE[s.name]?.color} strokeWidth="2.5" strokeDasharray={SOURCE_STYLE[s.name]?.dash} /></svg>
              {s.name} wind, {s.paths.length} particles
            </li>
          ))}
          <li className="flex items-center gap-1.5">
            <svg width="28" height="12" aria-hidden fill="var(--color-magenta)" stroke="var(--color-magenta)" strokeWidth="1.5">
              <path d="M6,1L11,6L6,11L1,6Z" /><path d="M22,1L27,6L22,11L17,6Z" fill="var(--color-card)" />
            </svg>
            {demo ? 'Fictional vessel' : 'Vessel'}, solid while its record covers this time
          </li>
        </ul>
        <p className="label">
          Each vessel is one recorded grid-cell position, so no routes are drawn. Coast: Natural Earth.
          {' '}<a href={c.mapUrl} target="_blank" rel="noopener noreferrer" className="underline text-ink">Classic map</a> (needs internet)
        </p>
        </div>
        <Locator at={slick} />
        </div>
      </div>
    </section>
  );
};
