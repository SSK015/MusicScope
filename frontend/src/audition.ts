import type { EventItem } from './types';

export function auditionWindow(
  event: Pick<EventItem, 'timestamp' | 'duration' | 'instrument'>,
  songDuration: number,
): { start: number; end: number } {
  if (!Number.isFinite(songDuration) || songDuration <= 0 || !Number.isFinite(event.timestamp)) {
    throw new Error('No audio time range is available for audition.');
  }
  const timestamp = Math.max(0, Math.min(event.timestamp, songDuration));
  const start = Math.max(0, timestamp - 0.08);
  const eventDuration = Number.isFinite(event.duration) ? Math.max(0, event.duration) : 0;
  const end = Math.min(songDuration, event.instrument === 'drums'
    ? timestamp + 0.65
    : start + Math.min(3, Math.max(0.9, eventDuration + 0.18)));
  return { start, end };
}
