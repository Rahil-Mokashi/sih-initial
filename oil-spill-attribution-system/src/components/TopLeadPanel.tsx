import React from 'react';
import type { CaseRecord, VesselLead } from '../types';
import { timeGap, vesselType } from '../lib/format';
import { LeadCaveat } from './LeadCaveat';
import { ScoreParts } from './ScoreParts';

interface TopLeadPanelProps {
  currentCase: CaseRecord;
  onOpenDossier: (vessel: VesselLead) => void;
}

export const TopLeadPanel: React.FC<TopLeadPanelProps> = ({ currentCase, onOpenDossier }) => {
  const lead = currentCase.topLead;
  if (!lead) {
    return (
      <aside className="card p-4 lg:w-[360px] shrink-0">
        <h2 className="font-serif text-lg font-semibold">Highest-ranked lead</h2>
        <p className="text-sm text-muted mt-1">This case has no ranking file yet. Run src/attribution/score_vessels.py.</p>
      </aside>
    );
  }
  return (
    <aside className="card p-4 sm:p-5 lg:w-[360px] shrink-0 space-y-4">
      <div>
        <p className="label">Highest-ranked lead</p>
        <h2 className="font-serif text-2xl font-semibold leading-tight">{lead.name}</h2>
        <p className="label mt-1">
          {vesselType(lead.vesselType)}{lead.flag && `, flag ${lead.flag}`}
          <br />
          MMSI {lead.mmsi || 'not given'}, IMO {lead.imo || 'not given'}
        </p>
      </div>
      <LeadCaveat text={currentCase.caveat} />
      {lead.stability && currentCase.stability && (
        <p className="text-sm">
          In the top {currentCase.stability.topK} in <strong>{lead.stability.topCount} of {currentCase.stability.scenarios}</strong> stress-test scenarios
          {lead.stability.topCountWithoutGap !== lead.stability.topCount && `, or ${lead.stability.topCountWithoutGap} with AIS gaps ignored`}.
        </p>
      )}
      <ScoreParts vessel={lead} />
      <dl className="text-sm space-y-2 border-t border-rule pt-3">
        <div>
          <dt className="label">Position</dt>
          <dd>{lead.distFromOriginKm.toFixed(1)} km from the modelled origin{lead.closestApproachKm != null && `; closest record ${lead.closestApproachKm.toFixed(1)} km`}</dd>
        </div>
        <div>
          <dt className="label">Timing</dt>
          <dd>Nearest record {timeGap(lead.timeGapHours)}; {lead.gfwPresenceRecords} presence record{lead.gfwPresenceRecords === 1 ? '' : 's'}</dd>
        </div>
        <div>
          <dt className="label">AIS signal</dt>
          <dd>{lead.aisStatus}</dd>
        </div>
      </dl>
      <button onClick={() => onOpenDossier(lead)} className="btn-primary w-full">Open vessel file</button>
    </aside>
  );
};
