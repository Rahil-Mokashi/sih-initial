import React, { useState } from 'react';
import { Search } from 'lucide-react';
import type { VesselLead } from '../types';
import { timeGap, vesselType } from '../lib/format';

interface RankedLeadsTableProps {
  candidates: VesselLead[];
  nCandidatesTotal: number;
  selectedId?: string | null;
  onOpenDossier: (vessel: VesselLead) => void;
  onSelectVessel?: (vessel: VesselLead) => void;
}

// Course and speed are not in the GFW data this project can reach, so there
// is no filter for them.
const TAGS = ['All leads', 'Near origin', 'Present at assumed release', 'AIS gap'];
const SHORT_LIST = 5;

export const Tag: React.FC<{ children: string }> = ({ children }) => (
  <span className="inline-block px-1.5 py-0.5 rounded text-xs bg-shallow text-ink">{children}</span>
);

export const RankedLeadsTable: React.FC<RankedLeadsTableProps> = ({
  candidates, nCandidatesTotal, selectedId, onOpenDossier, onSelectVessel,
}) => {
  const [query, setQuery] = useState('');
  const [tag, setTag] = useState(TAGS[0]);
  const [sortBy, setSortBy] = useState<'rank' | 'distance' | 'time'>('rank');
  const [showAll, setShowAll] = useState(false);

  const q = query.trim().toLowerCase();
  const matching = candidates
    .filter((v) => !q || [v.name, v.mmsi, v.imo].some((s) => s.toLowerCase().includes(q)))
    .filter((v) => tag === TAGS[0] || v.evidenceTags.some((t) => t.toLowerCase().includes(tag.toLowerCase())))
    .sort((a, b) =>
      sortBy === 'distance' ? a.distFromOriginKm - b.distFromOriginKm
        : sortBy === 'time' ? a.timeGapHours - b.timeGapHours
          : a.rank - b.rank);
  const shown = showAll ? matching : matching.slice(0, SHORT_LIST);

  return (
    <section className="card overflow-hidden" aria-labelledby="leads-title">
      <div className="px-4 sm:px-5 py-3 flex flex-wrap items-baseline justify-between gap-2">
        <h2 id="leads-title" className="font-serif text-xl font-semibold">Ranked leads</h2>
        <p className="label">{candidates.length} leads kept from {nCandidatesTotal} vessels scored</p>
      </div>

      <div className="px-4 sm:px-5 pb-3 flex flex-wrap items-center gap-2 border-b border-rule">
        <label className="relative grow max-w-xs">
          <span className="sr-only">Search by name, MMSI or IMO</span>
          <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-muted" aria-hidden />
          <input
            type="search"
            placeholder="Name, MMSI or IMO"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="w-full min-h-10 pl-9 pr-3 text-sm bg-card border border-rule rounded-md"
          />
        </label>
        <label className="text-sm">
          <span className="sr-only">Show</span>
          <select value={tag} onChange={(e) => setTag(e.target.value)} className="min-h-10 px-2 bg-card border border-rule rounded-md">
            {TAGS.map((t) => <option key={t}>{t}</option>)}
          </select>
        </label>
        <label className="text-sm">
          <span className="sr-only">Sort by</span>
          <select value={sortBy} onChange={(e) => setSortBy(e.target.value as typeof sortBy)} className="min-h-10 px-2 bg-card border border-rule rounded-md">
            <option value="rank">Sort by rank</option>
            <option value="distance">Sort by distance</option>
            <option value="time">Sort by time</option>
          </select>
        </label>
      </div>

      <table className="w-full text-left text-sm">
        <thead>
          <tr className="label border-b border-rule">
            <th className="py-2 pl-4 sm:pl-5 pr-2 font-normal">Rank</th>
            <th className="py-2 px-2 font-normal">Vessel</th>
            <th className="py-2 px-2 font-normal text-right">Score</th>
            <th className="py-2 px-2 font-normal hidden md:table-cell">From origin</th>
            <th className="py-2 px-2 pr-4 sm:pr-5 font-normal hidden md:table-cell">Evidence</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-rule">
          {shown.map((v) => (
            <tr
              key={v.id}
              onClick={() => onSelectVessel?.(v)}
              className={v.id === selectedId ? 'bg-magenta-wash' : 'hover:bg-paper'}
            >
              <td className="py-3 pl-4 sm:pl-5 pr-2 num align-top">{v.rank}</td>
              <td className="py-3 px-2 align-top">
                <button onClick={() => onOpenDossier(v)} className="font-semibold underline decoration-rule underline-offset-4 hover:decoration-ink text-left">
                  {v.name}
                </button>
                <p className="label">{vesselType(v.vesselType)}{v.flag && `, ${v.flag}`}, MMSI {v.mmsi || 'not given'}</p>
                <div className="md:hidden mt-1 space-y-1">
                  <p className="label">{v.distFromOriginKm.toFixed(1)} km, {timeGap(v.timeGapHours)}</p>
                  <div className="flex flex-wrap gap-1">{v.evidenceTags.map((t) => <Tag key={t}>{t}</Tag>)}</div>
                </div>
              </td>
              <td className="py-3 px-2 align-top text-right">
                <span className="num font-semibold">{v.rawScore.toFixed(3)}</span>
                <span className="label block">{v.matchScore}% match{v.scoreCapped && ', at floor'}</span>
              </td>
              <td className="py-3 px-2 align-top hidden md:table-cell">
                <span className="num">{v.distFromOriginKm.toFixed(1)} km</span>
                <span className="label block">{timeGap(v.timeGapHours)}</span>
              </td>
              <td className="py-3 px-2 pr-4 sm:pr-5 align-top hidden md:table-cell">
                <div className="flex flex-wrap gap-1">{v.evidenceTags.map((t) => <Tag key={t}>{t}</Tag>)}</div>
              </td>
            </tr>
          ))}
          {shown.length === 0 && (
            <tr><td colSpan={5} className="py-6 px-5 text-center text-muted">No leads match. Clear the search or choose All leads.</td></tr>
          )}
        </tbody>
      </table>

      <div className="px-4 sm:px-5 py-3 border-t border-rule flex flex-wrap items-center justify-between gap-2">
        <p className="label">Lower scores fit the modelled origin better. The match figure is not a probability.</p>
        {matching.length > SHORT_LIST && (
          <button onClick={() => setShowAll(!showAll)} className="btn-quiet">
            {showAll ? `Show first ${SHORT_LIST}` : `Show all ${matching.length}`}
          </button>
        )}
      </div>
    </section>
  );
};
