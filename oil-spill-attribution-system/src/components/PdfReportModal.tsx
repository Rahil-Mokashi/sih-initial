import React from 'react';
import { Printer } from 'lucide-react';
import type { CaseRecord } from '../types';
import { fetchReviews } from '../lib/api';
import { fmtPos, fmtTime, timeGap } from '../lib/format';
import { useFetch } from '../lib/useFetch';
import { Modal } from './Modal';
import { stabilityVerdict } from './RankingStability';
import { LeadCaveat } from './LeadCaveat';

interface PdfReportModalProps {
  currentCase: CaseRecord;
  onClose: () => void;
}

export const PdfReportModal: React.FC<PdfReportModalProps> = ({ currentCase: c, onClose }) => {
  const { environmental: env, provenance: p } = c;
  const { data: reviews } = useFetch(() => fetchReviews(c.id), c.id);
  return (
    <Modal
      wide
      title="Case report"
      subtitle="Preview of the printed page"
      onClose={onClose}
      actions={
        <button onClick={() => window.print()} className="btn-primary">
          <Printer className="w-4 h-4" aria-hidden /> Print or save PDF
        </button>
      }
    >
      <article className="space-y-6 text-sm leading-relaxed">
        <header className="border-b-2 border-ink pb-4">
          <p className="font-semibold text-magenta">Student prototype, not an official document</p>
          <h2 className="font-serif text-2xl sm:text-3xl font-semibold mt-1">Drift and vessel leads, case {c.code}</h2>
          <p className="label mt-1">
            {c.locationName}. Made for Smart India Hackathon problem SIH26143 on {new Date().toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })}.
          </p>
        </header>

        {c.notice && <p className="bg-buff rounded-md px-3 py-2 font-semibold">{c.notice}</p>}
        <LeadCaveat text={c.caveat} />

        <section>
          <h3 className="font-serif text-lg font-semibold">What was done</h3>
          <p className="max-w-[75ch]">
            A slick at {fmtPos(c.coordinates.lat, c.coordinates.lng, 3)} was imaged by {c.satelliteSensor} on {c.detectionTime}. It
            is {c.slickSource.charAt(0).toLowerCase() + c.slickSource.slice(1)}. A drift model stepped it back over
            an assumed {c.hoursBack} hours, to {c.originEstimatedTime}, and vessels with AIS records nearby were scored on distance, time and AIS gaps.
          </p>
        </section>

        <dl className="grid grid-cols-2 sm:grid-cols-3 gap-3 border-y border-rule py-3">
          <div><dt className="label">Slick to modelled origin</dt><dd className="num font-semibold">{env.driftBackDistanceKm.toFixed(1)} km</dd></div>
          <div>
            <dt className="label">Gap between wind sources</dt>
            <dd className="num font-semibold">{env.environmentalDisagreementKm != null ? `${env.environmentalDisagreementKm} km` : 'One source only'}</dd>
          </div>
          <div><dt className="label">Vessels scored</dt><dd className="num font-semibold">{env.vesselsEvaluated}</dd></div>
        </dl>

        <section>
          <h3 className="font-serif text-lg font-semibold">Leads to check</h3>
          {c.stability && (
            <p className="mb-2">
              <strong>Stress test: {stabilityVerdict(c.stability)}</strong>, out of {c.stability.scenarios}, {c.stability.scope}. The assumption ranges were chosen by hand, so these counts are not probabilities.
            </p>
          )}
          <p className="label mb-2">
            The {c.rankedCandidates.length} best-fitting of {c.nCandidatesTotal} vessels scored. Lower scores fit better. Scores are not calibrated and are not probabilities.
          </p>
          <ol className="divide-y divide-rule border-y border-rule">
            {c.rankedCandidates.map((v) => (
              <li key={v.id} className="py-2.5 break-inside-avoid">
                <div className="flex flex-wrap justify-between gap-x-4">
                  <p className="font-semibold">{v.rank}. {v.name}</p>
                  <p className="num">score {v.rawScore.toFixed(3)}{v.scoreCapped && ' (at floor)'}</p>
                </div>
                <p className="label">
                  MMSI {v.mmsi || 'not given'}, IMO {v.imo || 'not given'}, flag {v.flag || 'not given'}. {v.distFromOriginKm.toFixed(1)} km from origin, {timeGap(v.timeGapHours)}.
                </p>
                <p>{v.behaviorSummary}</p>
                {v.stability && c.stability && (
                  <p>
                    Top {c.stability.topK} in {v.stability.topCount} of {c.stability.scenarios} scenarios.
                    {v.stability.against.length > 0 && ` Against: ${v.stability.against.join('; ')}.`}
                  </p>
                )}
                {reviews?.filter((r) => r.vesselId === v.id).map((r) => (
                  <p key={r.id}>Review, {fmtTime(r.createdAt)}: <strong>{r.status}</strong>{r.note && `. ${r.note}`}</p>
                ))}
              </li>
            ))}
          </ol>
        </section>

        <section className="break-inside-avoid">
          <h3 className="font-serif text-lg font-semibold">Sources and limits</h3>
          <ul className="list-disc pl-5 space-y-1">
            <li>Drift: {p.driftModel}. The release time is assumed.</li>
            <li>Vessels: {p.aisSource}. A vessel that was not sending AIS cannot appear.</li>
            <li>Score weights were chosen by hand. No solved cases were available to calibrate them.</li>
          </ul>
        </section>
      </article>
    </Modal>
  );
};
