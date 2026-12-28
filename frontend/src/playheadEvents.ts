export const HIT_FLASH_SECONDS = 0.14;

export type PlayheadEvent = {
  id: string;
  timestamp: number;
  duration: number;
  instrument: string;
  event_type: string;
  review_status?: string;
};

export interface PlayheadIndex<T extends PlayheadEvent> {
  readonly events: readonly T[];
  readonly starts: readonly number[];
  readonly ends: readonly number[];
  readonly prefixMaxEnd: readonly number[];
}

function activeDuration<T extends PlayheadEvent>(event: T): number {
  const sustained = event.instrument !== 'drums'
    && (event.event_type === 'activity' || event.event_type === 'note')
    && Number.isFinite(event.duration)
    && event.duration > 0;
  return sustained ? event.duration : HIT_FLASH_SECONDS;
}

/** Build a stable event index without changing the input or event objects. */
export function buildPlayheadIndex<T extends PlayheadEvent>(events: readonly T[]): PlayheadIndex<T> {
  const timed = events.flatMap((event, order) => {
    if (event.review_status === 'rejected' || !Number.isFinite(event.timestamp) || event.timestamp < 0) return [];
    return [{ event, start: event.timestamp, end: event.timestamp + activeDuration(event), order }];
  }).sort((a, b) => a.start - b.start || a.order - b.order);

  const starts = timed.map(({ start }) => start);
  const ends = timed.map(({ end }) => end);
  const prefixMaxEnd: number[] = [];
  let maxEnd = Number.NEGATIVE_INFINITY;
  for (const end of ends) {
    maxEnd = Math.max(maxEnd, end);
    prefixMaxEnd.push(maxEnd);
  }

  return { events: timed.map(({ event }) => event), starts, ends, prefixMaxEnd };
}

function upperBound(values: readonly number[], value: number): number {
  let low = 0;
  let high = values.length;
  while (low < high) {
    const middle = low + Math.floor((high - low) / 2);
    if (values[middle] <= value) low = middle + 1;
    else high = middle;
  }
  return low;
}

function firstPrefixEndAfter(values: readonly number[], value: number, limit: number): number {
  let low = 0;
  let high = limit;
  while (low < high) {
    const middle = low + Math.floor((high - low) / 2);
    if (values[middle] > value) high = middle;
    else low = middle + 1;
  }
  return low;
}

/** Return all events active at the playhead in stable timestamp order. */
export function eventsAtPlayhead<T extends PlayheadEvent>(index: PlayheadIndex<T>, position: number): T[] {
  if (!Number.isFinite(position) || position < 0) return [];
  const end = upperBound(index.starts, position);
  const first = firstPrefixEndAfter(index.prefixMaxEnd, position, end);
  const active: T[] = [];
  for (let i = first; i < end; i += 1) {
    if (index.ends[i] > position) active.push(index.events[i]);
  }
  return active;
}
