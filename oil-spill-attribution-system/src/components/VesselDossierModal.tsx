import React from 'react';
import { Printer } from 'lucide-react';
import type { CaseRecord, VesselLead } from '../types';
import { fmtPos, fmtTime, vesselType } from '../lib/format';
import { Modal } from './Modal';
import { LeadCaveat } from './LeadCaveat';
import { ScoreParts } from './ScoreParts';
import { ReviewPanel } from './ReviewPanel';
import { ForAgainst } from './RankingStability';

interface VesselDossierModalProps {
  vessel: VesselLead;
  currentCase: CaseRecord;
  onClose: () => void;
}

const Block: React.FC<{ title: string; children: React.ReactNode }> = ({ title, children }) => (
  <section className="border-t border-rule pt-4">
    <h3 className="font-serif text-lg font-semibold mb-2">{title}</h3>
    {children}
  </section>
);

export const VesselDossierModal: React.FC<VesselDossierModalProps> = ({ vessel: v, currentCase, onClose }) => (
  <Modal
    wide
    title={v.name}
    subtitle={`Lead ${v.rank} of ${currentCase.rankedCandidates.length}, case ${currentCase.code}`}
    onClose={onClose}
    actions={
      <button onClick={() => window.print()} className="btn-quiet">
        <Printer className="w-4 h-4" aria-hidden /> Print
      </button>
    }
  >
    <div className="space-y-5 text-sm">
      <h2 className="hidden print:block font-serif text-2xl font-semibold">{v.name}: lead {v.rank}, case {currentCase.code}</h2>
      {currentCase.notice && <p className="bg-buff rounded-md px-3 py-2 font-semibold">{currentCase.notice}</p>}
        <LeadCaveat text={currentCase.caveat} />
      <p className="max-w-[70ch] leading-relaxed">{v.behaviorSummary}</p>

      {v.stability && currentCase.stability && (
        <Block title="Does it hold up?">
          <p className="mb-3">
            In the top {currentCase.stability.topK} in <strong>{v.stability.topCount} of {currentCase.stability.scenarios}</strong> scenarios
            {' '}({v.stability.topCountWithoutGap} with AIS gaps ignored), usually ranked {v.stability.rankP10} to {v.stability.rankP90},
            {' '}{currentCase.stability.scope}. This is not a probability.
          </p>
          <ForAgainst s={v.stability} />
        </Block>
      )}

      <Block title="Review log"><ReviewPanel caseId={currentCase.id} vesselId={v.id} /></Block>

      <Block title="How the score adds up"><ScoreParts vessel={v} /></Block>

      <Block title="AIS presence record">
        <dl className="grid sm:grid-cols-3 gap-3">
          <div><dt className="label">Begins</dt><dd>{fmtTime(v.entryTimestamp)}</dd></div>
          <div><dt className="label">Ends</dt><dd>{fmtTime(v.exitTimestamp)}</dd></div>
          <div><dt className="label">Grid cell</dt><dd>{fmtPos(...v.coordinates)}</dd></div>
        </dl>
        <p className="label mt-2">
          One position per record: the centre of a grid cell, not a GPS fix. A route cannot be drawn from it.
          {' '}{v.gfwPresenceRecords} record{v.gfwPresenceRecords === 1 ? '' : 's'} in the search period
          {v.closestApproachKm != null && `, the nearest ${v.closestApproachKm.toFixed(1)} km from the origin`}.
        </p>
      </Block>

      <Block title="AIS gap">
        <p>
          {v.aisStatus}.
          {v.aisGapCount > 0 && v.aisGapHours != null && ` The longest lasted ${v.aisGapHours.toFixed(1)} h`}
          {v.aisGapCount > 0 && v.aisGapDistanceKm != null && `, with ${v.aisGapDistanceKm.toFixed(0)} km between its two ends`}
          {v.aisGapCount > 0 && v.aisGapHours != null && '.'}
        </p>
        {v.aisGapCount > 0 && (
          <p className="label mt-1">
            The start time is not in the saved data, so this gap may not overlap the release. Gaps also have ordinary causes, such as poor receiver cover.
          </p>
        )}
      </Block>

      <Block title="Identity">
        <dl className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div><dt className="label">MMSI</dt><dd className="num">{v.mmsi || 'Not given'}</dd></div>
          <div><dt className="label">IMO</dt><dd className="num">{v.imo || 'Not given'}</dd></div>
          <div><dt className="label">Type</dt><dd>{vesselType(v.vesselType)}</dd></div>
          <div><dt className="label">Flag</dt><dd>{v.flag || 'Not given'}</dd></div>
        </dl>
        <p className="label mt-2">Owner, destination, length, course and speed are not in the data this project can reach.</p>
      </Block>
    </div>
  </Modal>
);
