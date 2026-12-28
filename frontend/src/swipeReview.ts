import { classifyDrumEvent } from './timelineHelpers.ts';
import type { DrumLane } from './timelineHelpers.ts';
import { reviewQueue, reviewStatus } from './reviewWorkflow.ts';
import type { ReviewStatus } from './reviewWorkflow.ts';
import type { EventItem } from './types';

export type SwipeLane = DrumLane | 'all';
export type StepSelection = { lane: PatternLane; step: number };
export type SwipeFilters = {
  lane?: SwipeLane;
  step?: StepSelection | null;
  positions?: ReadonlyMap<string, { lane: PatternLane; step: number }>;
  skipped?: ReadonlySet<string>;
};

export type PatternLane = 'kick' | 'snare' | 'hi_hat';

export const DRUM_LANES: readonly { lane: PatternLane; label: string; color: string }[] = [
  { lane: 'kick', label: 'Kick', color: '#ff858b' },
  { lane: 'snare', label: 'Snare', color: '#c6a2ff' },
  { lane: 'hi_hat', label: 'Hi-hat', color: '#f0c96e' },
];

export function drumLaneMeta(lane: DrumLane): { label: string; color: string } {
  const known = DRUM_LANES.find((item) => item.lane === lane);
  if (known) return { label: known.label, color: known.color };
  return lane === 'other'
    ? { label: 'Other', color: '#8ea0b8' }
    : { label: 'Unclassified', color: '#7d8ca2' };
}

export function buildSwipeQueue(
  events: readonly EventItem[],
  threshold: number,
  filters: SwipeFilters = {},
): EventItem[] {
  const candidates = reviewQueue(events.filter((event) => event.instrument === 'drums'), threshold);
  return candidates
    .map((event, index) => ({ event, index }))
    .filter(({ event }) => {
      if (!Number.isFinite(event.timestamp) || filters.skipped?.has(event.id)) return false;
      const lane = classifyDrumEvent(event.event_type);
      if (filters.lane && filters.lane !== 'all' && filters.lane !== lane) return false;
      if (filters.step) {
        const position = filters.positions?.get(event.id);
        if (!position || position.lane !== filters.step.lane || position.step !== filters.step.step) return false;
      }
      return true;
    })
    .sort((left, right) => left.event.timestamp - right.event.timestamp || left.index - right.index)
    .map(({ event }) => event);
}

export function swipeLaneCounts(events: readonly EventItem[]): Record<DrumLane, number> {
  const counts: Record<DrumLane, number> = { kick: 0, snare: 0, hi_hat: 0, other: 0, unknown: 0 };
  for (const event of events) {
    if (event.instrument === 'drums') counts[classifyDrumEvent(event.event_type)] += 1;
  }
  return counts;
}

export type SwipeUndo = {
  kind: 'decision' | 'skip';
  cardId: string | null;
  timestamp: number;
  ids: string[];
  previousStatus: ReviewStatus;
  threshold: number;
  lane: SwipeLane;
  step: StepSelection | null;
};

export function rememberSwipe(history: readonly SwipeUndo[], entry: SwipeUndo): SwipeUndo[] {
  return [...history, { ...entry, ids: [...entry.ids], step: entry.step ? { ...entry.step } : null }];
}

export function peekSwipeUndo(history: readonly SwipeUndo[]): SwipeUndo | null {
  return history.at(-1) ?? null;
}

export function completeSwipeUndo(history: readonly SwipeUndo[], entry: SwipeUndo): SwipeUndo[] {
  return history.at(-1) === entry ? history.slice(0, -1) : [...history];
}

export function statusDecision(status: ReviewStatus): 'accept' | 'reject' | 'reset' {
  return status === 'accepted' ? 'accept' : status === 'rejected' ? 'reject' : 'reset';
}

export function canRestoreSwipe(events: readonly EventItem[], entry: SwipeUndo): boolean {
  if (entry.kind === 'skip') return true;
  const byId = new Map(events.map((event) => [event.id, event]));
  return entry.ids.every((id) => {
    const event = byId.get(id);
    return !!event && reviewStatus(event) !== entry.previousStatus;
  });
}
