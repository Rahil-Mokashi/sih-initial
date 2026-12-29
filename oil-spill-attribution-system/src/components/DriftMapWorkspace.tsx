import React from 'react';
import { ExternalLink } from 'lucide-react';
import type { CaseRecord } from '../types';

/** The Leaflet map written by src/dashboard/build_map.py, shown in a frame. */
export const DriftMapWorkspace: React.FC<{ currentCase: CaseRecord }> = ({ currentCase: c }) => (
  <section className="card flex-1 min-w-0 flex flex-col overflow-hidden" aria-labelledby="map-title">
    <div className="px-4 py-3 flex flex-wrap items-center justify-between gap-2 border-b border-rule">
      <div>
        <h2 id="map-title" className="font-serif text-xl font-semibold">Drift map</h2>
        <p className="label">Modelled particle tracks, {c.hoursBack} h backward. Vessels are single grid-cell positions.</p>
      </div>
      <a href={c.mapUrl} target="_blank" rel="noopener noreferrer" className="btn-quiet">
        <ExternalLink className="w-4 h-4" aria-hidden /> Open alone
      </a>
    </div>
    <iframe key={c.id} src={c.mapUrl} title={`Drift map for ${c.code}`} className="w-full grow min-h-[460px] border-0 bg-shallow" />
  </section>
);
