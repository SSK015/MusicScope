import { classifyDrumEvent } from './timelineHelpers.ts';
import { reviewStatus } from './reviewWorkflow.ts';
import type { AnalysisResult, EventItem } from './types';

export type PatternLane = 'kick' | 'snare' | 'hi_hat';
export type PatternFilter = { lane: PatternLane; step: number };
export type PatternHitLocation = { bar: number; step: number; lane: PatternLane };
export type PatternBar = { index: number; start: number; end: number; eligibleSteps: Set<number> };
export type PatternCell = {
  lane: PatternLane;
  step: number;
  eventCount: number;
  hitBarCount: number;
  eligibleBarCount: number;
  rate: number;
  rare: boolean;
  common: boolean;
};
type BeatPoint = { index: number; time: number };
type BeatTimeline = {
  anchorTime: number;
  anchorBeat: number;
  secondsPerBeat: number | null;
  points: BeatPoint[];
  beatAt: (time: number) => number | null;
  timeAt: (beat: number) => number | null;
};
export type PatternModel = {
  available: boolean;
  meter: 3 | 4;
  steps: number;
  barCount: number;
  description: string;
  provisional: boolean;
  hits: Map<string, PatternHitLocation>;
  bars: PatternBar[];
  cells: Map<string, PatternCell>;
  barCells: Map<number, Set<string>>;
  duration: number;
  timeline: BeatTimeline | null;
  commonThreshold: number;
  rareThreshold: number;
};

const LANES: readonly PatternLane[] = ['kick', 'snare', 'hi_hat'];
const COMMON_STEP_RATE = 0.5;
const RARE_STEP_RATE = 0.1;
const GRID_EPSILON = 1e-9;

export type PatternOutlier = {
  rare: boolean;
  common: boolean;
  deviation: 'missing' | 'uncommon' | null;
  isOutlier: boolean;
};
export type PatternOutlierInput = Pick<PatternCell, 'rate' | 'hitBarCount' | 'eligibleBarCount'>;

export function classifyPatternOutlier(
  cell: PatternOutlierInput,
  presentInCurrentBar?: boolean,
): PatternOutlier {
  const hasHits = cell.hitBarCount > 0 && cell.eligibleBarCount > 0;
  const rate = Number.isFinite(cell.rate) ? Math.min(1, Math.max(0, cell.rate)) : 0;
  const rare = hasHits && rate < RARE_STEP_RATE;
  const common = hasHits && rate >= COMMON_STEP_RATE;
  const deviation = presentInCurrentBar == null
    ? null
    : common && !presentInCurrentBar
      ? 'missing'
      : !common && hasHits && presentInCurrentBar
        ? 'uncommon'
        : null;
  return { rare, common, deviation, isOutlier: rare || deviation !== null };
}

function cellKey(lane: PatternLane, step: number): string {
  return lane + ':' + step;
}

function finiteDuration(result: AnalysisResult): number {
  return Number.isFinite(result.duration) ? Math.max(0, result.duration) : 0;
}

function bpmPeriod(result: AnalysisResult): number | null {
  return Number.isFinite(result.bpm) && result.bpm != null && result.bpm > 0
    ? 60 / result.bpm
    : null;
}

function beatPoints(beats: readonly number[]): BeatPoint[] {
  const points: BeatPoint[] = [];
  for (let index = 0; index < beats.length; index += 1) {
    const time = beats[index];
    if (!Number.isFinite(time)) continue;
    if (points.length && time <= points[points.length - 1].time) continue;
    points.push({ index, time });
  }
  return points;
}

function observedSecondsPerBeat(points: readonly BeatPoint[]): number | null {
  const intervals: number[] = [];
  for (let index = 1; index < points.length; index += 1) {
    const previous = points[index - 1];
    const current = points[index];
    const interval = (current.time - previous.time) / (current.index - previous.index);
    if (Number.isFinite(interval) && interval > 0) intervals.push(interval);
  }
  if (!intervals.length) return null;
  intervals.sort((left, right) => left - right);
  const middle = Math.floor(intervals.length / 2);
  return intervals.length % 2
    ? intervals[middle]
    : (intervals[middle - 1] + intervals[middle]) / 2;
}

function beatAt(points: readonly BeatPoint[], secondsPerBeat: number | null, time: number): number | null {
  if (!Number.isFinite(time) || !points.length) return null;
  if (points.length === 1) {
    return secondsPerBeat == null ? null : points[0].index + (time - points[0].time) / secondsPerBeat;
  }
  const first = points[0];
  const last = points[points.length - 1];
  if (time <= first.time) {
    const next = points[1];
    return first.index + ((time - first.time) * (next.index - first.index)) / (next.time - first.time);
  }
  if (time >= last.time) {
    const previous = points[points.length - 2];
    return last.index + ((time - last.time) * (last.index - previous.index)) / (last.time - previous.time);
  }
  let low = 0;
  let high = points.length - 1;
  while (high - low > 1) {
    const middle = Math.floor((low + high) / 2);
    if (points[middle].time <= time) low = middle;
    else high = middle;
  }
  const left = points[low];
  const right = points[high];
  return left.index + ((time - left.time) / (right.time - left.time)) * (right.index - left.index);
}

function timeAt(points: readonly BeatPoint[], secondsPerBeat: number | null, beat: number): number | null {
  if (!Number.isFinite(beat) || !points.length) return null;
  if (points.length === 1) {
    return secondsPerBeat == null ? null : points[0].time + (beat - points[0].index) * secondsPerBeat;
  }
  const first = points[0];
  const last = points[points.length - 1];
  if (beat <= first.index) {
    const next = points[1];
    return first.time + ((beat - first.index) * (next.time - first.time)) / (next.index - first.index);
  }
  if (beat >= last.index) {
    const previous = points[points.length - 2];
    return last.time + ((beat - last.index) * (last.time - previous.time)) / (last.index - previous.index);
  }
  let low = 0;
  let high = points.length - 1;
  while (high - low > 1) {
    const middle = Math.floor((low + high) / 2);
    if (points[middle].index <= beat) low = middle;
    else high = middle;
  }
  const left = points[low];
  const right = points[high];
  return left.time + ((beat - left.index) / (right.index - left.index)) * (right.time - left.time);
}

function unavailable(meter: 3 | 4, description: string, provisional: boolean, duration: number): PatternModel {
  return {
    available: false,
    meter,
    steps: meter * 4,
    barCount: 0,
    description,
    provisional,
    hits: new Map(),
    bars: [],
    cells: new Map(),
    barCells: new Map(),
    duration,
    timeline: null,
    commonThreshold: COMMON_STEP_RATE,
    rareThreshold: RARE_STEP_RATE,
  };
}

function validDownbeatTime(value: unknown, duration: number): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= duration;
}

function anchorFromResult(
  result: AnalysisResult,
  points: readonly BeatPoint[],
  secondsPerBeat: number | null,
  duration: number,
): { time: number; beat: number; kind: 'grid' | 'predicted' } | null {
  const source = result.grid?.source;
  const index = result.grid?.first_downbeat_index;
  if ((source === 'human' || source === 'model') && Number.isInteger(index)
    && index != null && index >= 0 && index < result.beats.length) {
    const time = result.beats[index];
    if (validDownbeatTime(time, duration)) {
      const beat = points.find((point) => point.index === index)?.index;
      if (beat != null) return { time, beat, kind: 'grid' };
    }
  }
  const downbeat = result.downbeats.find((value) => validDownbeatTime(value, duration));
  if (downbeat == null) return null;
  if (!points.length) return { time: downbeat, beat: 0, kind: 'predicted' };
  const beat = beatAt(points, secondsPerBeat, downbeat);
  return beat == null ? null : { time: downbeat, beat, kind: 'predicted' };
}

function eventLocation(
  timestamp: number,
  timeline: BeatTimeline,
  meter: 3 | 4,
): { bar: number; step: number } | null {
  const beat = timeline.beatAt(timestamp);
  if (beat == null) return null;
  const rawStep = (beat - timeline.anchorBeat) * 4;
  if (!Number.isFinite(rawStep)) return null;
  const snappedStep = Math.floor(rawStep + 0.5 + GRID_EPSILON);
  const stepsPerBar = meter * 4;
  const bar = Math.floor(snappedStep / stepsPerBar);
  return { bar, step: snappedStep - bar * stepsPerBar };
}

function laneFor(event: EventItem): PatternLane | null {
  if (event.instrument !== 'drums') return null;
  const lane = classifyDrumEvent(event.event_type);
  return lane === 'kick' || lane === 'snare' || lane === 'hi_hat' ? lane : null;
}

export function buildPatternGrid(result: AnalysisResult): PatternModel {
  const duration = finiteDuration(result);
  const source = result.grid?.source;
  const knownMeter = source === 'human' || source === 'model';
  const requestedMeter = knownMeter ? result.grid?.beats_per_bar : null;
  const meter: 3 | 4 = requestedMeter === 3 || requestedMeter === 4 ? requestedMeter : 4;
  const meterConfirmed = source === 'human' && (requestedMeter === 3 || requestedMeter === 4);
  const beats = Array.isArray(result.beats) ? result.beats : [];
  const points = beatPoints(beats);
  const secondsPerBeat = observedSecondsPerBeat(points) ?? bpmPeriod(result);
  const anchor = anchorFromResult(result, points, secondsPerBeat, duration);
  const provisional = !meterConfirmed || anchor?.kind !== 'grid';

  if (duration <= 0) return unavailable(meter, 'No playable duration.', provisional, duration);
  if (!anchor) return unavailable(meter, 'No downbeat anchor is available.', provisional, duration);
  if (secondsPerBeat == null || !Number.isFinite(secondsPerBeat) || secondsPerBeat <= 0) {
    return unavailable(meter, 'Beat timing and BPM are unavailable.', provisional, duration);
  }

  const timeline: BeatTimeline = {
    anchorTime: anchor.time,
    anchorBeat: anchor.beat,
    secondsPerBeat,
    points,
    beatAt: (time) => points.length
      ? beatAt(points, secondsPerBeat, time)
      : Number.isFinite(time) ? anchor.beat + (time - anchor.time) / secondsPerBeat : null,
    timeAt: (beat) => points.length
      ? timeAt(points, secondsPerBeat, beat)
      : Number.isFinite(beat) ? anchor.time + (beat - anchor.beat) * secondsPerBeat : null,
  };
  const startBeat = timeline.beatAt(0);
  const endProbe = Math.max(0, duration - Math.min(1e-8, duration / 2));
  const endBeat = timeline.beatAt(endProbe);
  if (startBeat == null || endBeat == null || !Number.isFinite(startBeat) || !Number.isFinite(endBeat)) {
    return unavailable(meter, 'Beat timing cannot cover the song.', provisional, duration);
  }

  const stepsPerBar = meter * 4;
  const firstBar = Math.floor(((startBeat - anchor.beat) * 4) / stepsPerBar);
  const lastBar = Math.floor((((endBeat - anchor.beat) * 4) + GRID_EPSILON) / stepsPerBar);
  const bars: PatternBar[] = [];
  const barByIndex = new Map<number, PatternBar>();
  for (let index = firstBar; index <= lastBar; index += 1) {
    const start = timeline.timeAt(anchor.beat + (index * stepsPerBar) / 4);
    const end = timeline.timeAt(anchor.beat + ((index + 1) * stepsPerBar) / 4);
    if (start == null || end == null || !Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
    const eligibleSteps = new Set<number>();
    for (let step = 0; step < stepsPerBar; step += 1) {
      const slotStart = timeline.timeAt(anchor.beat + (index * stepsPerBar + step) / 4);
      const slotEnd = timeline.timeAt(anchor.beat + (index * stepsPerBar + step + 1) / 4);
      if (slotStart != null && slotEnd != null && slotEnd > 0 && slotStart < duration) eligibleSteps.add(step);
    }
    if (eligibleSteps.size) {
      const bar = { index, start, end, eligibleSteps };
      bars.push(bar);
      barByIndex.set(index, bar);
    }
  }

  const hits = new Map<string, PatternHitLocation>();
  const barCells = new Map<number, Set<string>>();
  const eventCounts = new Map<string, number>();
  const hitBars = new Map<string, Set<number>>();
  for (const event of result.events) {
    if (reviewStatus(event) === 'rejected' || !Number.isFinite(event.timestamp)
      || event.timestamp < 0 || event.timestamp >= duration) continue;
    const lane = laneFor(event);
    if (!lane) continue;
    const location = eventLocation(event.timestamp, timeline, meter);
    if (!location) continue;
    const key = cellKey(lane, location.step);
    hits.set(event.id, { ...location, lane });
    eventCounts.set(key, (eventCounts.get(key) ?? 0) + 1);
    const presentInBar = barCells.get(location.bar) ?? new Set<string>();
    presentInBar.add(key);
    barCells.set(location.bar, presentInBar);

    let eligibleBar = barByIndex.get(location.bar);
    if (!eligibleBar) {
      const start = timeline.timeAt(anchor.beat + (location.bar * stepsPerBar) / 4) ?? 0;
      const end = timeline.timeAt(anchor.beat + ((location.bar + 1) * stepsPerBar) / 4) ?? duration;
      eligibleBar = { index: location.bar, start, end, eligibleSteps: new Set() };
      bars.push(eligibleBar);
      barByIndex.set(location.bar, eligibleBar);
    }
    eligibleBar.eligibleSteps.add(location.step);
    const barsWithHit = hitBars.get(key) ?? new Set<number>();
    barsWithHit.add(location.bar);
    hitBars.set(key, barsWithHit);
  }

  bars.sort((left, right) => left.index - right.index);
  const eligibleBarCounts = new Map<string, number>();
  for (const bar of bars) {
    for (const step of bar.eligibleSteps) {
      for (const lane of LANES) {
        const key = cellKey(lane, step);
        eligibleBarCounts.set(key, (eligibleBarCounts.get(key) ?? 0) + 1);
      }
    }
  }
  const cells = new Map<string, PatternCell>();
  for (const lane of LANES) {
    for (let step = 0; step < stepsPerBar; step += 1) {
      const key = cellKey(lane, step);
      const eligibleBarCount = eligibleBarCounts.get(key) ?? 0;
      const hitBarCount = hitBars.get(key)?.size ?? 0;
      const rate = eligibleBarCount ? hitBarCount / eligibleBarCount : 0;
      const outlier = classifyPatternOutlier({ rate, hitBarCount, eligibleBarCount });
      cells.set(key, {
        lane,
        step,
        eventCount: eventCounts.get(key) ?? 0,
        hitBarCount,
        eligibleBarCount,
        rate,
        rare: outlier.rare,
        common: outlier.common,
      });
    }
  }

  let description: string;
  if (meterConfirmed) {
    description = meter + '/4 confirmed';
  } else if (source === 'model' && (requestedMeter === 3 || requestedMeter === 4)) {
    description = meter + '/4 estimated';
  } else {
    description = '4/4 reference';
  }
  description += anchor.kind === 'grid' ? ' · selected downbeat' : ' · predicted downbeat';

  return {
    available: true,
    meter,
    steps: stepsPerBar,
    barCount: bars.length,
    description,
    provisional,
    hits,
    bars,
    cells,
    barCells,
    duration,
    timeline,
    commonThreshold: COMMON_STEP_RATE,
    rareThreshold: RARE_STEP_RATE,
  };
}

export function patternPosition(
  model: PatternModel,
  timestamp: number,
): { bar: number; step: number; phase: number } | null {
  if (!model.available || !model.timeline || !Number.isFinite(timestamp)
    || timestamp < 0 || timestamp > model.duration) return null;
  const beat = model.timeline.beatAt(timestamp);
  if (beat == null) return null;
  const rawStep = (beat - model.timeline.anchorBeat) * 4;
  if (!Number.isFinite(rawStep)) return null;
  const bar = Math.floor(rawStep / model.steps);
  const withinBar = rawStep - bar * model.steps;
  const step = Math.min(model.steps - 1, Math.floor(withinBar + GRID_EPSILON));
  return { bar, step, phase: Math.min(1, Math.max(0, withinBar / model.steps)) };
}

function localBeatDuration(beats: readonly number[], timestamp: number): number | null {
  const times = beats.filter(Number.isFinite).slice().sort((left, right) => left - right);
  const intervals: { start: number; end: number; length: number }[] = [];
  for (let index = 1; index < times.length; index += 1) {
    const start = times[index - 1];
    const end = times[index];
    if (end > start) intervals.push({ start, end, length: end - start });
  }
  if (!intervals.length) return null;
  const containing = intervals.find((interval) => timestamp >= interval.start && timestamp < interval.end);
  if (containing) return containing.length;
  return timestamp < intervals[0].start ? intervals[0].length : intervals[intervals.length - 1].length;
}

export function beatWindow(result: AnalysisResult, timestamp: number): { start: number; end: number } {
  const duration = finiteDuration(result);
  if (duration <= 0) return { start: 0, end: 0 };
  const center = Number.isFinite(timestamp) ? Math.min(duration, Math.max(0, timestamp)) : 0;
  const fallback = Math.max(0.05, Math.min(0.5, duration / 4));
  const interval = localBeatDuration(result.beats, center) ?? bpmPeriod(result) ?? fallback;
  let start = Math.max(0, center - interval);
  let end = Math.min(duration, center + interval);
  if (end <= start) {
    if (center >= duration) start = Math.max(0, duration - Math.max(interval, duration / 2));
    else end = Math.min(duration, center + Math.max(interval, duration / 2));
  }
  return { start, end };
}
