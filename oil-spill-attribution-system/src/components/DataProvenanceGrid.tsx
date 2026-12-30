import React from 'react';
import type { CaseRecord } from '../types';

export const DataProvenanceGrid: React.FC<{ currentCase: CaseRecord }> = ({ currentCase }) => {
  const p = currentCase.provenance;
  const rows = [
    ['Slick position', 'PANGAEA labelled Sentinel-1 slicks', currentCase.slickSource],
    ['Drift', p.driftModel, p.driftDetail],
    ['Vessels', p.aisSource, p.aisDetail],
    ['Detector', p.detectionModel, p.detectionDetail],
    ['Training images', p.trainingDataset, p.trainingDetail],
  ];
  return (
    <section className="card px-4 sm:px-5 py-4" aria-labelledby="sources-title">
      <h2 id="sources-title" className="font-serif text-xl font-semibold mb-2">Where the numbers come from</h2>
      <dl className="divide-y divide-rule text-sm">
        {rows.map(([k, main, detail]) => (
          <div key={k} className="py-2 sm:grid sm:grid-cols-[9rem_1fr] gap-4">
            <dt className="text-muted">{k}</dt>
            <dd>{main}<span className="label block">{detail}</span></dd>
          </div>
        ))}
      </dl>
    </section>
  );
};
