// A vessel worth checking. Every field comes from backend/main.py's
// adapt_vessel(); values the GFW access tier does not return (owner, length,
// speed, course) are left out rather than guessed.
export interface VesselLead {
  id: string;
  rank: number;
  name: string;
  mmsi: string;
  imo: string;
  flag: string;
  vesselType: string;
  /** (1 - rawScore) as a percentage. Uncalibrated; never a probability. */
  matchScore: number;
  /** distanceTerm + timeTerm - gapBonus, floored at 0. Lower is a closer fit. */
  rawScore: number;
  distanceTerm: number;
  timeTerm: number;
  gapBonus: number;
  scoreCapped: boolean;
  distFromOriginKm: number;
  timeGapHours: number;
  aisStatus: string;
  aisGapCount: number;
  aisGapIntentional: boolean;
  aisGapHours: number | null;
  aisGapDistanceKm: number | null;
  closestApproachKm: number | null;
  gfwPresenceRecords: number;
  entryTimestamp?: string;
  exitTimestamp?: string;
  evidenceTags: string[];
  behaviorSummary: string;
  /** [lat, lng], the centre of a GFW grid cell, not a GPS fix. */
  coordinates: [number, number];
  stability?: LeadStability | null;
}

/** One lead's results across the stress-test scenarios. Counts, not probabilities. */
export interface LeadStability {
  topCount: number;
  topCountWithoutGap: number;
  rankP10: number;
  rankMedian: number;
  rankP90: number;
  rankMedianWithoutGap: number;
  for: string[];
  against: string[];
}

export interface CaseStability {
  scenarios: number;
  seed: number;
  topK: number;
  poolSize: number;
  scope: string;
  ranges: Record<string, [number, number]>;
  hasStableLead: boolean;
  stableLeadId: string | null;
  stableLeadName: string | null;
}

export interface GeometricCharacterization {
  areaPx: number;
  lengthPx: number;
  widthPx: number;
  orientationDeg: number;
  elongation: number;
  connectedComponents: number;
}

export interface TimelineEvent {
  time: string | null;
  source: string;
  event: string;
  type: 'sar' | 'ais' | 'drift' | 'weather';
  basis: 'assumed' | 'modelled' | 'recorded' | 'fictional';
}

export interface CaseRecord {
  id: string;
  dataMode: 'real' | 'demo';
  /** Shown wherever demo data is; null for real cases. */
  notice: string | null;
  code: string;
  name: string;
  locationName: string;
  region: string;
  detectionTime: string;
  originEstimatedTime: string;
  slickSource: string;
  summary: string;
  caveat: string;
  satelliteSensor: string;
  mapUrl: string;
  coordinates: { lat: number; lng: number };
  hoursBack: number;
  environmental: {
    driftBackDistanceKm: number;
    vesselsEvaluated: number;
    /** Null unless the case has both wind sources. */
    environmentalDisagreementKm: number | null;
    era5OriginCoords: [number, number];
    ncepOriginCoords: [number, number] | null;
    detectionCoords: [number, number];
  };
  topLead: VesselLead | null;
  rankedCandidates: VesselLead[];
  nCandidatesTotal: number;
  stability: CaseStability | null;
  provenance: {
    trainingDataset: string;
    trainingDetail: string;
    detectionModel: string;
    detectionDetail: string;
    driftModel: string;
    driftDetail: string;
    aisSource: string;
    aisDetail: string;
  };
  evidenceTimeline: TimelineEvent[];
}

export type ActiveTab = 'detection' | 'drift' | 'attribution' | 'evidence';

/** GET /api/methodology: constants read from the Python modules themselves. */
export interface Methodology {
  drift: {
    available: boolean;
    windagePct?: number;
    deflectionDeg?: number;
    integration?: string;
    waveDrift?: boolean;
    hoursBack: number | null;
    hoursForward: number | null;
    particles: number | null;
    windSources: string[];
  };
  scoring: {
    distanceWeight: number;
    timeWeight: number;
    distanceScaleKm: number;
    timeScaleHours: number;
    gapIntentionalBonus: number;
    gapAnyBonus: number;
    searchPaddingDeg: number;
    dateWindowDays: number;
    calibrated: boolean;
  };
  detection: {
    iou: number;
    precision: number;
    recall: number;
    lookalikeFalseAlarmPct: number;
    cleanOceanFalseAlarmPct: number;
    threshold: number;
    validationImages: number;
    source: string;
  };
  caveat: string;
}

export interface StatusCheck {
  name: string;
  state: 'ok' | 'missing' | 'not_checked';
  detail: string;
}

export interface SystemStatus {
  checks: StatusCheck[];
  external: StatusCheck[];
}

/** One pre-rendered held-out tile; not tied to either drift case. */
export interface DetectionDemoResult {
  demoImage: string | null;
  overlayUrl: string | null;
  groundTruth: GeometricCharacterization | null;
  prediction: GeometricCharacterization | null;
  checkpoint: string | null;
}

export interface DetectionUploadResult {
  overlayPngBase64: string;
  geometry: GeometricCharacterization;
  checkpoint: string;
  inputFormat: 'geotiff_dB' | 'generic_image_best_effort';
  threshold: number;
  resizedTo: [number, number];
  originalSize: [number, number];
  note: string;
}

/** GET /api/cases/{id}/tracks. Each path is hourly [lon, lat] points, from
    hoursBack before the image to hoursForward after it. */
export interface CaseTracks {
  imageTime: string;
  hoursBack: number;
  hoursForward: number;
  slickBox: [west: number, south: number, east: number, north: number] | null;
  sources: { name: string; paths: [number, number][][] }[];
}

export interface GalleryTile {
  id: string;
  label: 'oil' | 'lookalike' | 'no_oil';
  threshold: number;
  iou: number;
  precision: number;
  recall: number;
  predictedOilPct: number;
  trueOilPct: number;
  sourceName: string;
  images: { raw: string; gt: string; pred: string };
}

export interface DetectionGallery {
  canUpload: boolean;
  maxUploadMb: number;
  selection: string;
  tiles: GalleryTile[];
}

export const REVIEW_STATUSES = ['needs more evidence', 'unlikely', 'worth follow-up'] as const;

export interface Review {
  id: number;
  vesselId: string;
  status: (typeof REVIEW_STATUSES)[number];
  note: string;
  createdAt: string;
}
