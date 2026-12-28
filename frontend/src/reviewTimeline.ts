import { medianBeatInterval } from './timelineHelpers.ts';

export const LOW_CONFIDENCE_THRESHOLD = 0.6;
const TIMELINE_POSITION_EPSILON = 0.001;

type ReviewEvent = {
  id: string;
  timestamp: number;
  confidence?: number | null;
  verified: boolean;
};

/** Returns whether an event has a known, low confidence score and is unverified. */
export function isUncertain(event: Pick<ReviewEvent, 'confidence' | 'verified'>): boolean {
  return !event.verified
    && typeof event.confidence === 'number'
    && Number.isFinite(event.confidence)
    && event.confidence >= 0
    && event.confidence < LOW_CONFIDENCE_THRESHOLD;
}

/** Finds the next low-confidence event in time order, wrapping to the first. */
export function nextUncertain<T extends ReviewEvent>(
  events: readonly T[],
  position: number,
  currentId?: string,
): T | null {
  const chronological = events
    .map((event, index) => ({ event, index }))
    .filter(({ event }) => Number.isFinite(event.timestamp))
    .sort((a, b) => {
      if (a.event.timestamp < b.event.timestamp) return -1;
      if (a.event.timestamp > b.event.timestamp) return 1;
      return a.index - b.index;
    });
  const candidates = chronological.filter(({ event }) => isUncertain(event));
  if (candidates.length === 0) return null;

  const current = currentId == null
    ? undefined
    : chronological.find(({ event }) => event.id === currentId);
  if (
    current
    && Number.isFinite(position)
    && Math.abs(current.event.timestamp - position) <= TIMELINE_POSITION_EPSILON
  ) {
    const simultaneous = candidates.find(({ event, index }) =>
      event.timestamp === current.event.timestamp && index > current.index);
    if (simultaneous) return simultaneous.event;
  }

  if (Number.isFinite(position)) {
    const next = candidates.find(({ event }) =>
      event.timestamp > position + TIMELINE_POSITION_EPSILON);
    if (next) return next.event;
  }
  return candidates[0].event;
}

/**
 * Groups close events for dense timeline display.
 *
 * Finite timestamps are sorted ascending with input order preserved for ties.
 * Invalid timestamps stay in stable order after finite timestamps and remain
 * singleton groups. An invalid scale also falls back to singleton groups.
 */
export function groupHits<T extends { timestamp: number }>(
  hits: readonly T[],
  pixelsPerSecond: number,
  minimumSpacing = 6,
): T[][] {
  const sorted = hits
    .map((hit, index) => ({ hit, index }))
    .sort((a, b) => {
      const aTime = a.hit.timestamp;
      const bTime = b.hit.timestamp;
      const aFinite = Number.isFinite(aTime);
      const bFinite = Number.isFinite(bTime);

      if (aFinite !== bFinite) return aFinite ? -1 : 1;
      if (aFinite && bFinite) {
        if (aTime < bTime) return -1;
        if (aTime > bTime) return 1;
      }
      return a.index - b.index;
    })
    .map(({ hit }) => hit);

  if (!Number.isFinite(pixelsPerSecond) || pixelsPerSecond <= 0) {
    return sorted.map((hit) => [hit]);
  }

  const spacing = Number.isFinite(minimumSpacing) && minimumSpacing >= 0
    ? minimumSpacing
    : 6;
  const groups: T[][] = [];

  for (const hit of sorted) {
    const currentGroup = groups[groups.length - 1];
    const previousHit = currentGroup?.[currentGroup.length - 1];
    const currentTimestamp = hit.timestamp;
    const previousTimestamp = previousHit?.timestamp;

    if (
      currentGroup
      && Number.isFinite(currentTimestamp)
      && Number.isFinite(previousTimestamp)
      && (
        currentTimestamp === previousTimestamp
        || (currentTimestamp - previousTimestamp) * pixelsPerSecond < spacing
      )
    ) {
      currentGroup.push(hit);
    } else {
      groups.push([hit]);
    }
  }

  return groups;
}

/**
 * Density thresholds: beat labels need 12 px per beat; eighth-note labels
 * need 12 px per half-beat; beat counts need 18 px per half-beat.
 */
export function beatGridDetail(
  beats: number[],
  pixelsPerSecond: number,
): { showBeats: boolean; showEighths: boolean; showCounts: boolean } {
  const hidden = { showBeats: false, showEighths: false, showCounts: false };
  const interval = medianBeatInterval(beats);
  if (interval == null || !Number.isFinite(pixelsPerSecond) || pixelsPerSecond <= 0) {
    return hidden;
  }

  const beatPixels = interval * pixelsPerSecond;
  const halfBeatPixels = beatPixels / 2;
  return {
    showBeats: beatPixels >= 12,
    showEighths: halfBeatPixels >= 12,
    showCounts: halfBeatPixels >= 18,
  };
}
