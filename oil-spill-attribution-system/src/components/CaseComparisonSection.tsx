import React from 'react';
import type { CaseRecord } from '../types';

interface CaseComparisonSectionProps {
  cases: CaseRecord[];
  currentCaseId: string;
  onSelectCase: (id: string) => void;
}

export const CaseComparisonSection: React.FC<CaseComparisonSectionProps> = ({ cases, currentCaseId, onSelectCase }) => (
  <section className="card overflow-hidden" aria-labelledby="compare-title">
    <h2 id="compare-title" className="font-serif text-xl font-semibold px-4 sm:px-5 py-3">Both cases side by side</h2>
    <div className="grid md:grid-cols-2 border-t border-rule divide-y md:divide-y-0 md:divide-x divide-rule">
      {cases.map((c) => {
        const active = c.id === currentCaseId;
        const gap = c.environmental.environmentalDisagreementKm;
        return (
          <div key={c.id} className={`p-4 sm:p-5 ${active ? 'bg-shallow/40' : ''}`}>
            <div className="flex items-center justify-between gap-3 mb-2">
              <h3 className="font-semibold">{c.code}</h3>
              {active
                ? <span className="label">Open now</span>
                : <button onClick={() => onSelectCase(c.id)} className="btn-quiet">Open case</button>}
            </div>
            <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
              <dt className="text-muted">Place</dt><dd>{c.locationName}</dd>
              <dt className="text-muted">Image taken</dt><dd>{c.detectionTime}</dd>
              <dt className="text-muted">Slick to origin</dt><dd className="num">{c.environmental.driftBackDistanceKm.toFixed(1)} km</dd>
              <dt className="text-muted">Wind sources differ by</dt><dd className="num">{gap != null ? `${gap} km` : 'one source only'}</dd>
              <dt className="text-muted">Vessels scored</dt><dd className="num">{c.environmental.vesselsEvaluated}</dd>
              <dt className="text-muted">Highest-ranked lead</dt>
              <dd>{c.topLead ? `${c.topLead.name}, score ${c.topLead.rawScore.toFixed(3)}` : 'No ranking file'}</dd>
            </dl>
          </div>
        );
      })}
    </div>
  </section>
);
