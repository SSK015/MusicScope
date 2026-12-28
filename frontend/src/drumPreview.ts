import { classifyDrumEvent, type DrumLane } from './timelineHelpers.ts';
import type { AnalysisResult, EventItem } from './types.ts';
import type { PlaybackManifest, PlaybackSegment, PlaybackTrack } from './segmentTransport.ts';

export type PreviewVoice = DrumLane;

export const DRUM_PREVIEW_VOICES = [
  { key: 'kick', label: 'Kick' },
  { key: 'snare', label: 'Snare' },
  { key: 'hi_hat', label: 'Hi-hat' },
  { key: 'other', label: 'Other' },
  { key: 'unknown', label: 'Unknown' },
] as const satisfies readonly { key: PreviewVoice; label: string }[];

const SAMPLE_RATE = 44_100;
const SEGMENT_SECONDS = 4;
const MASTER_GAIN = 0.42;
const SAMPLE_BOUNDARY_EPSILON = 1e-9;

const TAIL_SECONDS: Record<PreviewVoice, number> = {
  kick: 0.6,
  snare: 0.28,
  hi_hat: 0.12,
  other: 0.72,
  unknown: 0.18,
};

export function previewTrackKey(voice: PreviewVoice): string {
  return 'preview:' + voice;
}

export function previewVoice(track: string): PreviewVoice | null {
  if (!track.startsWith('preview:')) return null;
  const candidate = track.slice('preview:'.length);
  return DRUM_PREVIEW_VOICES.find((voice) => voice.key === candidate)?.key ?? null;
}

function segmentsForTrack(duration: number, voice: PreviewVoice): PlaybackSegment[] {
  const segments: PlaybackSegment[] = [];
  for (let index = 0; index * SEGMENT_SECONDS < duration; index += 1) {
    const start = index * SEGMENT_SECONDS;
    const segmentDuration = Math.min(SEGMENT_SECONDS, duration - start);
    segments.push({
      index,
      start,
      duration: segmentDuration,
      offset: 0,
      buffer_duration: segmentDuration,
      url: 'internal:drum-preview/' + voice + '/' + index,
      bytes: 0,
    });
  }
  return segments;
}

export function buildDrumPreviewManifest(
  result: Pick<AnalysisResult, 'id' | 'duration' | 'revision' | 'events'>,
): PlaybackManifest {
  const duration = Number.isFinite(result.duration) ? Math.max(0, result.duration) : 0;
  const populatedVoices = new Set(
    result.events
      .filter((event) => event.instrument === 'drums' && event.review_status !== 'rejected')
      .map((event) => classifyDrumEvent(event.event_type)),
  );
  const tracks: Record<string, PlaybackTrack> = {};

  for (const voice of DRUM_PREVIEW_VOICES) {
    if (!populatedVoices.has(voice.key)) continue;
    tracks[previewTrackKey(voice.key)] = {
      segments: segmentsForTrack(duration, voice.key),
    };
  }

  return {
    version: 1,
    generation: 'drum-preview:' + result.id + ':' + result.revision,
    segment_seconds: SEGMENT_SECONDS,
    sample_rate: SAMPLE_RATE,
    duration,
    tracks,
  };
}

function eventNoiseSeed(event: EventItem): number {
  let seed = 0x811c9dc5;
  const input = event.id + ':' + event.event_type + ':' + String(event.timestamp);
  for (let index = 0; index < input.length; index += 1) {
    seed = Math.imul(seed ^ input.charCodeAt(index), 0x01000193);
  }
  return seed >>> 0;
}

/** Random-access deterministic noise so a chunk can start in the middle of an event tail. */
function noiseAt(seed: number, sampleIndex: number): number {
  let value = (seed ^ Math.imul(sampleIndex + 1, 0x9e3779b1)) >>> 0;
  value = Math.imul(value ^ (value >>> 16), 0x7feb352d);
  value = Math.imul(value ^ (value >>> 15), 0x846ca68b);
  value = (value ^ (value >>> 16)) >>> 0;
  return (value / 0xffffffff) * 2 - 1;
}

function voiceSample(
  voice: PreviewVoice,
  elapsedSamples: number,
  sampleRate: number,
  seed: number,
): number {
  const time = elapsedSamples / sampleRate;
  const noiseIndex = Math.max(0, Math.floor(elapsedSamples));

  switch (voice) {
    case 'kick': {
      const sweepRate = 18;
      const startFrequency = 165;
      const bodyFrequency = 42;
      const phase = 2 * Math.PI * (
        bodyFrequency * time
        + (startFrequency - bodyFrequency) * (1 - Math.exp(-sweepRate * time)) / sweepRate
      );
      return Math.exp(-7.5 * time) * Math.cos(phase);
    }
    case 'snare': {
      const body = Math.cos(2 * Math.PI * 185 * time);
      const noise = noiseAt(seed, noiseIndex);
      return Math.exp(-20 * time) * (0.78 * noise + 0.32 * body);
    }
    case 'hi_hat': {
      const mainCurrent = noiseAt(seed, noiseIndex);
      const mainPrevious = noiseAt(seed, noiseIndex - 1);
      const secondSeed = seed ^ 0x68bc21eb;
      const secondCurrent = noiseAt(secondSeed, noiseIndex);
      const secondPrevious = noiseAt(secondSeed, noiseIndex - 1);
      const highPassedNoise = 0.58 * (mainCurrent - mainPrevious)
        + 0.3 * (secondCurrent - secondPrevious);
      const shortClick = 0.08 * Math.exp(-85 * time);
      return Math.exp(-34 * time) * (highPassedNoise + shortClick);
    }
    case 'other': {
      const body = Math.cos(2 * Math.PI * 112 * time);
      const noise = noiseAt(seed ^ 0x02e5be93, noiseIndex);
      return Math.exp(-5.5 * time) * (0.66 * body + 0.24 * noise);
    }
    case 'unknown': {
      const body = Math.cos(2 * Math.PI * 735 * time);
      const noise = noiseAt(seed ^ 0x967a889b, noiseIndex);
      return Math.exp(-31 * time) * (0.46 * body + 0.44 * noise);
    }
  }
}

export function renderDrumPreview(
  events: readonly EventItem[],
  voice: PreviewVoice,
  start: number,
  frameCount: number,
  sampleRate: number,
): Float32Array {
  if (!Number.isFinite(start)) throw new RangeError('start must be finite');
  if (!Number.isInteger(frameCount) || frameCount < 0) {
    throw new RangeError('frameCount must be a non-negative integer');
  }
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
    throw new RangeError('sampleRate must be a positive finite number');
  }

  const chunkStartSample = Math.round(start * sampleRate);
  if (!Number.isSafeInteger(chunkStartSample)) throw new RangeError('start is outside the supported sample range');

  const accumulated = new Float64Array(frameCount);
  const voiceTailSamples = TAIL_SECONDS[voice] * sampleRate;

  for (const event of events) {
    if (event.instrument !== 'drums' || event.review_status === 'rejected') continue;
    if (classifyDrumEvent(event.event_type) !== voice || !Number.isFinite(event.timestamp)) continue;

    const eventSample = event.timestamp * sampleRate;
    if (!Number.isFinite(eventSample)) continue;
    const firstEventSample = Math.ceil(eventSample - SAMPLE_BOUNDARY_EPSILON);
    const eventEndSample = Math.ceil(eventSample + voiceTailSamples - SAMPLE_BOUNDARY_EPSILON);
    const firstFrame = Math.max(0, firstEventSample - chunkStartSample);
    const endFrame = Math.min(frameCount, eventEndSample - chunkStartSample);
    if (firstFrame >= endFrame) continue;

    const seed = eventNoiseSeed(event);
    for (let frame = firstFrame; frame < endFrame; frame += 1) {
      const absoluteSample = chunkStartSample + frame;
      const elapsedSamples = absoluteSample - eventSample;
      if (elapsedSamples < -SAMPLE_BOUNDARY_EPSILON || elapsedSamples >= voiceTailSamples) continue;
      accumulated[frame] += voiceSample(voice, Math.max(0, elapsedSamples), sampleRate, seed);
    }
  }

  const pcm = new Float32Array(frameCount);
  for (let frame = 0; frame < frameCount; frame += 1) {
    pcm[frame] = Math.tanh(accumulated[frame] * MASTER_GAIN);
  }
  return pcm;
}
