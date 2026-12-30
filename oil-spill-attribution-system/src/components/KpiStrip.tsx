import React from 'react';
import type { CaseRecord } from '../types';

const Kpi: React.FC<{ label: string; value: string; unit?: string; note: string }> = ({ label, value, unit, note }) => (
  <div className="px-4 py-3 border-rule odd:border-r lg:border-r lg:last:border-r-0 nth-[n+3]:border-t lg:nth-[n+3]:border-t-0">
    <dt className="label">{label}</dt>
    <dd>
      <span className="num text-2xl font-semibold">{value}</span>
      {unit && <span className="text-sm text-muted ml-1">{unit}</span>}
      <span className="label block mt-0.5">{note}</span>
    </dd>
  </div>
);

export const KpiStrip: React.FC<{ currentCase: CaseRecord }> = ({ currentCase: c }) => {
  const { environmental: env, topLead } = c;
  return (
    <section className="px-4 sm:px-6 pt-5 space-y-3">
      <div>
        <h1 className="font-serif text-2xl sm:text-3xl font-semibold leading-tight">{c.name}</h1>
        <p className="font-serif italic text-era5">{c.locationName}</p>
        <p className="text-sm mt-2 max-w-[75ch]">{c.summary}</p>
        <p className="label mt-1">Slick: {c.slickSource}.</p>
      </div>
      <dl className="card grid grid-cols-2 lg:grid-cols-4">
        <Kpi label="Slick to modelled origin" value={env.driftBackDistanceKm.toFixed(1)} unit="km" note={`${c.hoursBack} h backward drift, ERA5 wind`} />
        <Kpi
          label="Gap between wind sources"
          value={env.environmentalDisagreementKm?.toFixed(2) ?? 'n/a'}
          unit={env.environmentalDisagreementKm != null ? 'km' : undefined}
          note={env.environmentalDisagreementKm != null ? 'ERA5 origin to NCEP/NCAR origin' : 'Only one wind source here'}
        />
        <Kpi label="Vessels scored" value={String(env.vesselsEvaluated)} note={`${c.rankedCandidates.length} kept as leads`} />
        <Kpi
          label="Highest-ranked lead"
          value={topLead ? topLead.rawScore.toFixed(3) : 'none'}
          unit={topLead ? 'score' : undefined}
          note={topLead ? `${topLead.name}. Lower is a closer fit${topLead.scoreCapped ? '; at the floor' : ''}` : 'No ranking file for this case'}
        />
      </dl>
    </section>
  );
};
