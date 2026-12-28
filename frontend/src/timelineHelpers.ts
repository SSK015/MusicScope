import type { EventItem, GridInfo } from './types';

export type DrumLane = 'kick' | 'snare' | 'hi_hat' | 'other' | 'unknown';

export interface BeatCountLabel {
  time: number;
  text: string;
  kind: 'beat' | 'subdivision';
  beatIndex: number;
  barStart: boolean;
}

export interface BeatReferenceGrid {
  meter: 3 | 4;
  anchorIndex: number | null;
  labels: BeatCountLabel[];
  barStartIndices: number[];
  confirmed: boolean;
  description: string;
}

export function classifyDrumEvent(eventType: string): DrumLane {
  const normalized = eventType.trim().toLowerCase().replaceAll('-', '_').replaceAll(' ', '_');
  if (normalized === 'kick' || normalized === 'bass_drum') return 'kick';
  if (normalized === 'snare' || normalized === 'snare_drum') return 'snare';
  if (normalized === 'hi_hat' || normalized === 'hihat' || normalized === 'closed_hi_hat' || normalized === 'open_hi_hat') {
    return 'hi_hat';
  }
  if (normalized === 'crash' || normalized === 'ride' || normalized === 'tom') return 'other';
  return 'unknown';
}

export function groupDrumEvents(events: EventItem[]): Record<DrumLane, EventItem[]> {
  const groups: Record<DrumLane, EventItem[]> = {
    kick: [],
    snare: [],
    hi_hat: [],
    other: [],
    unknown: [],
  };
  for (const event of events) groups[classifyDrumEvent(event.event_type)].push(event);
  return groups;
}

function nearestBeatIndex(beats: number[], timestamp: number): number | null {
  if (!Number.isFinite(timestamp) || beats.length === 0) return null;
  let nearest = 0;
  let distance = Math.abs(beats[0] - timestamp);
  for (let index = 1; index < beats.length; index += 1) {
    const nextDistance = Math.abs(beats[index] - timestamp);
    if (nextDistance < distance) {
      nearest = index;
      distance = nextDistance;
    }
  }
  return nearest;
}

export function buildBeatReferenceGrid(
  beats: number[],
  downbeats: number[],
  grid: GridInfo,
): BeatReferenceGrid {
  const knownMeter = (grid.source === 'human' || grid.source === 'model')
    && (grid.beats_per_bar === 3 || grid.beats_per_bar === 4);
  const meter: 3 | 4 = knownMeter ? grid.beats_per_bar as 3 | 4 : 4;
  const validFirstIndex = Number.isInteger(grid.first_downbeat_index)
    && grid.first_downbeat_index != null
    && grid.first_downbeat_index >= 0
    && grid.first_downbeat_index < beats.length
    ? grid.first_downbeat_index
    : null;
  const predictedAnchor = downbeats.length > 0 ? nearestBeatIndex(beats, downbeats[0]) : null;
  const anchorIndex = validFirstIndex ?? predictedAnchor;
  const labels: BeatCountLabel[] = [];
  const barStartIndices: number[] = [];

  if (anchorIndex != null) {
    for (let index = anchorIndex; index < beats.length; index += 1) {
      const time = beats[index];
      if (!Number.isFinite(time)) continue;
      const offset = index - anchorIndex;
      const beatNumber = (offset % meter) + 1;
      const barStart = offset % meter === 0;
      labels.push({ time, text: String(beatNumber), kind: 'beat', beatIndex: index, barStart });
      if (barStart) barStartIndices.push(index);

      const next = beats[index + 1];
      if (next != null && Number.isFinite(next) && next > time) {
        labels.push({
          time: (time + next) / 2,
          text: '&',
          kind: 'subdivision',
          beatIndex: index,
          barStart: false,
        });
      }
    }
  }

  const description = knownMeter
    ? meter + '/4 ' + (grid.source === 'human' ? 'human-confirmed' : 'model-predicted')
    : '4/4 reference count · meter and bar downbeats unconfirmed';
  return { meter, anchorIndex, labels, barStartIndices, confirmed: knownMeter, description };
}

export function medianBeatInterval(beats: number[]): number | null {
  const deltas: number[] = [];
  for (let index = 1; index < beats.length; index += 1) {
    const delta = beats[index] - beats[index - 1];
    if (Number.isFinite(delta) && delta > 0) deltas.push(delta);
  }
  if (deltas.length === 0) return null;
  deltas.sort((a, b) => a - b);
  const middle = Math.floor(deltas.length / 2);
  return deltas.length % 2 === 1 ? deltas[middle] : (deltas[middle - 1] + deltas[middle]) / 2;
}
