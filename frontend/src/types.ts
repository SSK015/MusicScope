export type JobStatus = 'queued' | 'running' | 'complete' | 'failed';
export type Instrument = 'vocals' | 'drums' | 'bass' | 'guitar' | 'piano' | 'other';
export type EventSource = 'model' | 'heuristic' | 'human';
export type ConfidenceKind = 'model' | 'heuristic' | 'none';

export interface Job {
  id: string;
  filename: string;
  status: JobStatus;
  progress: number;
  stage: string;
  error: string | null;
  created_at: string;
  cached?: boolean;
}

export interface Health {
  status: string;
  mode?: string;
  inference_enabled?: boolean;
  device: { cuda: boolean; name: string | null };
  capabilities: { separators: string[]; drum_backends: string[] };
}

export interface Track {
  instrument: Instrument;
  available: boolean;
  audio_url: string | null;
  method: string;
  peaks: number[];
}

export interface PlaybackSegment {
  index: number;
  start: number;
  duration: number;
  offset: number;
  buffer_duration: number;
  url: string;
  bytes: number;
}

export interface PlaybackTrack {
  segments: PlaybackSegment[];
}

export interface PlaybackManifest {
  version: 1;
  generation: string;
  segment_seconds: number;
  sample_rate: number;
  duration: number;
  tracks: Record<string, PlaybackTrack>;
}

export interface BeatPosition {
  bar: number | null;
  beat: number | null;
  subdivision: number | null;
}

export interface EventItem {
  id: string;
  timestamp: number;
  duration: number;
  instrument: Instrument;
  event_type: string;
  beat_position: BeatPosition | null;
  confidence: number | null;
  confidence_kind: ConfidenceKind;
  verified: boolean;
  review_status?: 'unreviewed' | 'accepted' | 'rejected';
  source: EventSource;
  original: Record<string, unknown> | null;
  method: string;
}

export interface GridInfo {
  beats_per_bar: number | null;
  first_downbeat_index: number | null;
  source: 'unknown' | 'human' | 'model' | string;
}

export interface AnalysisResult {
  schema_version: 1;
  id: string;
  filename: string;
  duration: number;
  sample_rate: number;
  revision: number;
  bpm: number | null;
  beats: number[];
  downbeats: number[];
  time_signature: string | null;
  grid: GridInfo;
  tracks: Track[];
  events: EventItem[];
  warnings: string[];
  provenance: Record<string, unknown>;
  waveform: number[];
  playback?: PlaybackManifest | null;
}

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

const rawBasePath = import.meta.env.VITE_BASE_PATH ?? import.meta.env.BASE_URL ?? '/';
const trimmedBasePath = rawBasePath.trim().replace(/^\/+|\/+$/g, '');
const appBasePath = trimmedBasePath ? '/' + trimmedBasePath + '/' : '/';

export function withBasePath(path: string): string {
  if (/^(?:[a-z]+:)?\/\//i.test(path)) return path;
  const route = path.startsWith('/') ? path : '/' + path;
  if (appBasePath === '/') return route;
  if (route === appBasePath.slice(0, -1) || route.startsWith(appBasePath)) return route;
  return appBasePath.slice(0, -1) + route;
}

export async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(withBasePath(url), init);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`.trim();
    try {
      const payload = (await response.json()) as { detail?: unknown; message?: unknown };
      const value = payload.detail ?? payload.message;
      if (typeof value === 'string') detail = value;
      else if (value != null) detail = JSON.stringify(value) ?? String(value);
    } catch {
      const text = await response.text().catch(() => '');
      if (text) detail = text.slice(0, 500);
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

export function apiErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    return error.status === 409
      ? `Version conflict (HTTP 409): ${error.detail || 'Analysis results were updated by another editor. Refresh and try again.'}`
      : `HTTP ${error.status}: ${error.detail}`;
  }
  if (error instanceof Error) return error.message;
  return 'An unknown error occurred';
}
