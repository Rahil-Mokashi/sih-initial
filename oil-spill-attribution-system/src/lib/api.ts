import type { CaseRecord, CaseTracks, DetectionDemoResult, DetectionGallery, DetectionUploadResult, Methodology, Review, SystemStatus } from '../types';

// Proxied to backend/main.py by vite.config.ts. For a build served elsewhere,
// set VITE_API_BASE.
const BASE: string = import.meta.env.VITE_API_BASE ?? '';

/** FastAPI puts the reason in `detail`; show that rather than raw JSON. */
async function failure(res: Response, what: string): Promise<Error> {
  const body = await res.json().catch(() => null);
  const detail = typeof body?.detail === 'string' ? body.detail : `HTTP ${res.status}`;
  return new Error(`${what}: ${detail}`);
}

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) throw await failure(res, `Could not load ${path}`);
  return res.json() as Promise<T>;
}

export const fetchCases = () => getJson<CaseRecord[]>('/api/cases');
export const fetchTracks = (caseId: string) => getJson<CaseTracks>(`/api/cases/${caseId}/tracks`);
export const fetchMethodology = () => getJson<Methodology>('/api/methodology');
export const fetchStatus = () => getJson<SystemStatus>('/api/status');
export const fetchDetectionDemo = () => getJson<DetectionDemoResult>('/api/detection/demo');

export const fetchGallery = () => getJson<DetectionGallery>('/api/detection/gallery');
export const fetchReviews = (caseId: string) => getJson<Review[]>(`/api/cases/${caseId}/reviews`);

export async function addReview(caseId: string, review: Pick<Review, 'vesselId' | 'status' | 'note'>): Promise<Review> {
  const res = await fetch(`${BASE}/api/cases/${caseId}/reviews`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(review),
  });
  if (!res.ok) throw await failure(res, 'The review was not saved');
  return res.json() as Promise<Review>;
}

export async function uploadForDetection(file: File): Promise<DetectionUploadResult> {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${BASE}/api/detect`, { method: 'POST', body: form });
  if (!res.ok) throw await failure(res, 'Detection did not run');
  return res.json() as Promise<DetectionUploadResult>;
}
