import React from 'react';
import type { VesselLead } from '../types';

/** The raw sum behind a lead's score, before the percentage. */
export const ScoreParts: React.FC<{ vessel: VesselLead }> = ({ vessel: v }) => (
  <div className="text-sm">
    <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1">
      <dt>Distance from origin ({v.distFromOriginKm.toFixed(1)} km)</dt>
      <dd className="num text-right">{v.distanceTerm.toFixed(3)}</dd>
      <dt>Time from assumed release ({v.timeGapHours.toFixed(1)} h)</dt>
      <dd className="num text-right">+ {v.timeTerm.toFixed(3)}</dd>
      <dt>AIS gap adjustment</dt>
      <dd className="num text-right">− {v.gapBonus.toFixed(3)}</dd>
      <dt className="border-t border-rule pt-1 font-semibold">Score (lower is a closer fit)</dt>
      <dd className="num text-right border-t border-rule pt-1 font-semibold">{v.rawScore.toFixed(3)}</dd>
    </dl>
    <p className="label mt-2">
      Shown elsewhere as a {v.matchScore}% match, which is one minus this score. It is not calibrated and is not a probability.
      {v.scoreCapped && ' This lead has hit the floor of the scale: the gap adjustment took the score to 0, so 100% does not mean a perfect fit.'}
    </p>
  </div>
);
