import React from 'react';
import type { CaseRecord, TimelineEvent, VesselLead } from '../types';
import { fmtPos, fmtTime } from '../lib/format';
import { LeadCaveat } from './LeadCaveat';

interface EvidenceHubViewProps {
  currentCase: CaseRecord;
  onOpenDossier: (vessel: VesselLead) => void;
}

const BASIS: Record<TimelineEvent['basis'], { label: string; dot: string }> = {
  recorded: { label: 'Recorded in a source dataset', dot: 'bg-ink border-ink' },
  modelled: { label: 'Output of the drift model', dot: 'bg-shallow border-era5' },
  fictional: { label: 'Invented for the demo', dot: 'bg-buff border-caution' },
  assumed: { label: 'Assumed, not measured', dot: 'bg-card border-magenta border-dashed' },
};

export const EvidenceHubView: React.FC<EvidenceHubViewProps> = ({ currentCase: c, onOpenDossier }) => {
  const gap = c.environmental.environmentalDisagreementKm;
  return (
    <>
      <LeadCaveat text={c.caveat} />
      <section className="card p-4 sm:p-5" aria-labelledby="sources3-title">
        <h2 id="sources3-title" className="font-serif text-xl font-semibold mb-3">Three kinds of evidence</h2>
        <div className="grid md:grid-cols-3 gap-5 text-sm">
          <div>
            <h3 className="font-semibold">Radar image</h3>
            <p>Slick at {fmtPos(c.coordinates.lat, c.coordinates.lng, 3)}, {c.satelliteSensor}, {c.detectionTime}.</p>
            <p className="label mt-1">{c.slickSource}.</p>
          </div>
          <div>
            <h3 className="font-semibold">Drift model</h3>
            <p>Traced {c.environmental.driftBackDistanceKm.toFixed(1)} km back over an assumed {c.hoursBack} h.</p>
            {gap != null && <p className="label mt-1">The two wind sources put the origin {gap} km apart.</p>}
          </div>
          <div>
            <h3 className="font-semibold">Vessel records</h3>
            <p>{c.nCandidatesTotal} vessels had AIS records in the search box.</p>
            <p className="label mt-1">Vessels that never sent AIS cannot appear.</p>
          </div>
        </div>
        {c.topLead && (
          <button onClick={() => onOpenDossier(c.topLead!)} className="btn-quiet mt-4">
            Open highest-ranked lead: {c.topLead.name}
          </button>
        )}
      </section>

      <section className="card p-4 sm:p-5" aria-labelledby="timeline-title">
        <h2 id="timeline-title" className="font-serif text-xl font-semibold">Timeline</h2>
        <ul className="flex flex-wrap gap-x-5 gap-y-1 mt-1 mb-4">
          {Object.entries(BASIS).filter(([k]) => c.evidenceTimeline.some((e) => e.basis === k)).map(([, b]) => (
            <li key={b.label} className="label flex items-center gap-1.5">
              <span className={`w-3 h-3 rounded-full border-2 ${b.dot}`} aria-hidden />{b.label}
            </li>
          ))}
        </ul>
        <ol className="relative space-y-4 before:absolute before:left-[7px] before:top-2 before:bottom-2 before:w-px before:bg-rule">
          {c.evidenceTimeline.map((item, i) => (
            <li key={i} className="relative pl-7">
              <span className={`absolute left-0 top-1 w-[15px] h-[15px] rounded-full border-2 ${BASIS[item.basis].dot}`} aria-hidden />
              <p className="text-sm">{item.event}<span className="sr-only">. {BASIS[item.basis].label}</span></p>
              <p className="label"><span className="num">{fmtTime(item.time)}</span>, {item.source}</p>
            </li>
          ))}
        </ol>
      </section>
    </>
  );
};
