import React from 'react';
import type { Methodology } from '../types';
import { fetchMethodology } from '../lib/api';
import { useFetch } from '../lib/useFetch';
import { Modal } from './Modal';
import { LeadCaveat } from './LeadCaveat';

const Section: React.FC<{ title: string; children: React.ReactNode }> = ({ title, children }) => (
  <section className="space-y-2">
    <h3 className="font-serif text-lg font-semibold">{title}</h3>
    {children}
  </section>
);

const Body: React.FC<{ m: Methodology }> = ({ m }) => {
  const { drift: d, scoring: s, detection: det } = m;
  return (
    <div className="space-y-6 text-sm leading-relaxed max-w-[65ch]">
      <LeadCaveat text={m.caveat} />
      <Section title="Finding slicks in radar images">
        <p>
          A U-Net with a ResNet18 encoder marks possible oil in Sentinel-1 tiles. It is weak, and it raises many
          false alarms. On {det.validationImages} validation images at a {det.threshold} threshold it scored:
        </p>
        <dl className="grid grid-cols-[1fr_auto] gap-x-6 gap-y-1 max-w-sm">
          <dt>Oil-tile IoU</dt><dd className="num text-right">{det.iou.toFixed(4)}</dd>
          <dt>Precision</dt><dd className="num text-right">{det.precision.toFixed(4)}</dd>
          <dt>Recall</dt><dd className="num text-right">{det.recall.toFixed(4)}</dd>
          <dt>Lookalike tiles with a false alarm</dt><dd className="num text-right">{det.lookalikeFalseAlarmPct}%</dd>
          <dt>Clean-ocean tiles with a false alarm</dt><dd className="num text-right">{det.cleanOceanFalseAlarmPct}%</dd>
        </dl>
        <p className="label">Source: {det.source}</p>
        <p>The two cases do not use this model. They start from slicks already labelled in the PANGAEA dataset.</p>
      </Section>
      <Section title="Tracing the slick back">
        {d.particles && d.hoursBack ? (
          <p>
            {d.particles} particles start inside a box around the slick and are stepped {d.hoursBack} hours back
            {d.hoursForward ? ` and ${d.hoursForward} hours forward` : ''}, once with each wind source ({d.windSources.join(' and ')}).
          </p>
        ) : (
          <p>No case file is loaded, so the window and particle count are not shown.</p>
        )}
        {d.available ? (
          <p>
            Each step adds the HYCOM current to {d.windagePct}% of the wind, turned {d.deflectionDeg}° to allow for the
            Earth's rotation. {d.integration}. {!d.waveDrift && 'Drift caused by waves is not modelled.'}
          </p>
        ) : (
          <p>The drift module could not be loaded here, so its constants are not shown.</p>
        )}
        <p>The release time is not measured. It is always taken as the start of the backward window.</p>
      </Section>
      <Section title="Ranking vessels">
        <p>
          Vessels with Global Fishing Watch AIS records within {s.searchPaddingDeg}° of the slick and {s.dateWindowDays} days
          either side are scored. Lower is a closer fit.
        </p>
        <ul className="list-disc pl-5 space-y-1">
          <li>Distance from the origin: {s.distanceWeight * 100}% of the score, at its maximum from {s.distanceScaleKm} km.</li>
          <li>Time from the assumed release: {s.timeWeight * 100}% of the score, at its maximum from {s.timeScaleHours} h.</li>
          <li>
            AIS gap: subtracts {s.gapIntentionalBonus} if GFW marks it likely intentional, {s.gapAnyBonus} if not. The gap
            can fall anywhere in the search period, so it may have nothing to do with the release.
          </li>
        </ul>
        <p>These weights were chosen by hand. There is no set of solved cases to calibrate them against.</p>
      </Section>
    </div>
  );
};

export const HelpCenterModal: React.FC<{ onClose: () => void }> = ({ onClose }) => {
  const { data, error } = useFetch(fetchMethodology);
  return (
    <Modal title="How it works" subtitle="Numbers are read from the code that runs" onClose={onClose}>
      {error && <p className="text-sm text-caution">{error}</p>}
      {!data && !error && <p className="text-sm text-muted">Loading…</p>}
      {data && <Body m={data} />}
    </Modal>
  );
};
