import React, { useState } from 'react';
import { REVIEW_STATUSES, type Review } from '../types';
import { addReview, fetchReviews } from '../lib/api';
import { fmtTime } from '../lib/format';
import { useFetch } from '../lib/useFetch';

const NOTE_MAX = 1000;
const sentence = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

export const ReviewPanel: React.FC<{ caseId: string; vesselId: string }> = ({ caseId, vesselId }) => {
  const { data, error } = useFetch(() => fetchReviews(caseId), caseId);
  const [added, setAdded] = useState<Review[]>([]);
  const [status, setStatus] = useState<Review['status']>(REVIEW_STATUSES[0]);
  const [note, setNote] = useState('');
  const [saving, setSaving] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  const history = [...added, ...(data ?? []).filter((r) => r.vesselId === vesselId)];

  const save = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setProblem(null);
    try {
      const review = await addReview(caseId, { vesselId, status, note });
      setAdded([review, ...added]);
      setNote('');
    } catch (err) {
      setProblem(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-4">
      <form onSubmit={save} className="no-print space-y-3">
        <fieldset>
          <legend className="label mb-1">Your view of this lead</legend>
          <div className="flex flex-wrap gap-2">
            {REVIEW_STATUSES.map((s) => (
              <label key={s} className={`min-h-10 px-3 inline-flex items-center gap-2 rounded-md border cursor-pointer ${s === status ? 'border-ink bg-shallow font-semibold' : 'border-rule'}`}>
                <input type="radio" name="status" checked={s === status} onChange={() => setStatus(s)} className="accent-ink" />{sentence(s)}
              </label>
            ))}
          </div>
        </fieldset>
        <label className="block">
          <span className="label">Note (optional)</span>
          <textarea value={note} onChange={(e) => setNote(e.target.value)} maxLength={NOTE_MAX} rows={2} className="w-full mt-1 p-2 bg-card border border-rule rounded-md" />
        </label>
        <div className="flex flex-wrap items-center gap-3">
          <button type="submit" disabled={saving} className="btn-primary">{saving ? 'Saving…' : 'Add review'}</button>
          <p className="label">Saved on this computer. Entries cannot be edited or removed, and there is no login, so no name is kept.</p>
        </div>
      </form>
      {(problem ?? error) && <p role="alert" className="text-caution">{problem ?? error}</p>}
      <div aria-live="polite">
        {history.length === 0 ? <p className="text-muted">{data ? 'No reviews yet.' : ''}</p> : (
          <ol className="divide-y divide-rule border-y border-rule">
            {history.map((r) => (
              <li key={r.id} className="py-2">
                <p><strong>{sentence(r.status)}</strong> <span className="label">{fmtTime(r.createdAt)}</span></p>
                {r.note && <p className="whitespace-pre-wrap break-words">{r.note}</p>}
              </li>
            ))}
          </ol>
        )}
      </div>
    </div>
  );
};
