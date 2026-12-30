import React from 'react';
import type { CaseRecord, CaseStability, LeadStability, VesselLead } from '../types';

export function stabilityVerdict(s: CaseStability): string {
  return s.hasStableLead
    ? `${s.stableLeadName} holds up best: in the top ${s.topK} in at least half of the scenarios`
    : `No stable lead: no vessel reaches the top ${s.topK} in half of the scenarios`;
}

/** Evidence for and against, given equal room. */
export const ForAgainst: React.FC<{ s: LeadStability }> = ({ s }) => (
  <div className="grid sm:grid-cols-2 gap-4 text-sm">
    {([['For', s.for, 'Nothing in this test counts for it.'], ['Against', s.against, 'Nothing in this test counts against it. That is not proof.']] as const).map(
      ([title, points, none]) => (
        <div key={title}>
          <h4 className="font-semibold mb-1">{title} this lead</h4>
          {points.length === 0 ? <p className="text-muted">{none}</p> : (
            <ul className="list-disc pl-5 space-y-1">{points.map((p) => <li key={p}>{p}</li>)}</ul>
          )}
        </div>
      ),
    )}
  </div>
);

/** Rank range on a shared scale: bar = 10th to 90th percentile, tick = middle
    rank, ring = middle rank with the AIS gap ignored. */
const RankRange: React.FC<{ s: LeadStability; max: number }> = ({ s, max }) => {
  const x = (rank: number) => `${((Math.min(rank, max) - 1) / (max - 1)) * 100}%`;
  return (
    <div className="relative h-5 mx-2" aria-hidden>
      <div className="absolute inset-x-0 top-1/2 h-px bg-rule" />
      <div
        className="absolute top-1/2 h-2 -translate-y-1/2 rounded bg-era5/35"
        style={{ left: `calc(${x(s.rankP10)} - 4px)`, right: `calc(100% - ${x(s.rankP90)} - 4px)` }}
      />
      <div className="absolute top-0.5 h-4 w-1 -translate-x-1/2 rounded-sm bg-ink" style={{ left: x(s.rankMedian) }} />
      {s.rankMedianWithoutGap !== s.rankMedian && (
        <div className="absolute top-1/2 w-3 h-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-magenta bg-card" style={{ left: x(s.rankMedianWithoutGap) }} />
      )}
    </div>
  );
};

interface RankingStabilityProps {
  currentCase: CaseRecord;
  onOpenDossier: (vessel: VesselLead) => void;
}

export const RankingStability: React.FC<RankingStabilityProps> = ({ currentCase, onOpenDossier }) => {
  const s = currentCase.stability;
  if (!s) return null;
  const rows = currentCase.rankedCandidates
    .filter((v): v is VesselLead & { stability: LeadStability } => !!v.stability)
    .sort((a, b) => b.stability.topCount - a.stability.topCount || a.stability.rankMedian - b.stability.rankMedian || a.rank - b.rank)
    .slice(0, 7);
  const max = Math.max(5, ...rows.map((v) => v.stability.rankP90));
  const r = s.ranges;

  return (
    <section className="card overflow-hidden" aria-labelledby="stability-title">
      <div className="px-4 sm:px-5 pt-4 pb-3">
        <h2 id="stability-title" className="font-serif text-xl font-semibold">Would these leads survive different assumptions?</h2>
        <p className={`mt-2 px-3 py-2 rounded-md font-semibold ${s.hasStableLead ? 'bg-shallow' : 'bg-caution-wash'}`}>{stabilityVerdict(s)}.</p>
        <p className="text-sm mt-2 max-w-[75ch]">
          The vessels were ranked again {s.scenarios} times, {s.scope}, each time with a randomly drawn wind source, release time and set of weights.
          The counts show how much the order depends on our assumptions. They are not probabilities.
        </p>
      </div>

      <table className="w-full text-sm text-left">
        <thead>
          <tr className="label border-y border-rule">
            <th className="font-normal py-2 pl-4 sm:pl-5 pr-2">Vessel</th>
            <th className="font-normal py-2 px-2 text-right">Times in top {s.topK}</th>
            <th className="font-normal py-2 px-2 pr-4 sm:pr-5 w-[40%] md:w-1/2">
              <span className="flex justify-between mx-2 num"><span>1</span><span className="font-sans">Rank range</span><span>{max}</span></span>
            </th>
          </tr>
        </thead>
        <tbody className="divide-y divide-rule">
          {rows.map((v) => {
            const st = v.stability;
            return (
              <tr key={v.id}>
                <td className="py-2.5 pl-4 sm:pl-5 pr-2">
                  <button onClick={() => onOpenDossier(v)} className="font-semibold text-left underline decoration-rule underline-offset-4 hover:decoration-ink">{v.name}</button>
                  <span className="label block">main rank {v.rank}</span>
                </td>
                <td className="py-2.5 px-2 text-right">
                  <span className="num font-semibold">{st.topCount}</span><span className="label"> of {s.scenarios}</span>
                  {st.topCountWithoutGap < st.topCount && <span className="label block">{st.topCountWithoutGap} without its AIS gap</span>}
                </td>
                <td className="py-2.5 px-2 pr-4 sm:pr-5" title={`Middle rank ${st.rankMedian}; ${st.rankP10} to ${st.rankP90} in most scenarios`}>
                  <RankRange s={st} max={max} />
                  <span className="label block text-center">
                    usually {st.rankP10 === st.rankP90 ? st.rankP10 : `${st.rankP10} to ${st.rankP90}`}, middle {st.rankMedian}
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <div className="px-4 sm:px-5 py-3 border-t border-rule space-y-2">
        <ul className="label flex flex-wrap gap-x-5 gap-y-1">
          <li className="flex items-center gap-1.5"><span className="w-5 h-2 rounded bg-era5/35" aria-hidden />8 in 10 scenarios fall here</li>
          <li className="flex items-center gap-1.5"><span className="w-1 h-4 rounded-sm bg-ink" aria-hidden />Middle rank</li>
          <li className="flex items-center gap-1.5"><span className="w-3 h-3 rounded-full border-2 border-magenta" aria-hidden />Middle rank, AIS gap ignored</li>
        </ul>
        <details className="text-sm">
          <summary className="font-semibold py-1.5">What was varied</summary>
          <ul className="list-disc pl-5 mt-1 space-y-1">
            <li>Release {r.release_hours_back.join(' to ')} h before the image, at that point on a random particle's track</li>
            <li>Wind source: either one used for this case</li>
            <li>Distance scale {r.distance_scale_km.join(' to ')} km; time scale {r.time_scale_hours.join(' to ')} h</li>
            <li>Weight on distance {r.distance_weight.join(' to ')}, the rest on time</li>
            <li>AIS-gap adjustment {r.gap_bonus.join(' to ')}</li>
          </ul>
          <p className="label mt-2">These ranges were chosen, not measured. Seed {s.seed}, so the result repeats.</p>
        </details>
      </div>
    </section>
  );
};
