import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildPlayheadIndex,
  eventsAtPlayhead,
  HIT_FLASH_SECONDS,
  type PlayheadEvent,
} from '../src/playheadEvents.ts';

function event(id: string, timestamp: number, fields: Partial<PlayheadEvent> = {}): PlayheadEvent {
  return { id, timestamp, duration: 0, instrument: 'drums', event_type: 'kick', ...fields };
}

const ids = (items: readonly PlayheadEvent[]) => items.map((item) => item.id);

test('onsets are inclusive and point flashes and sustained events end exclusively', () => {
  const hit = event('hit', 1, { duration: 9 });
  const activity = event('activity', 2, { instrument: 'vocals', event_type: 'activity', duration: 2 });
  const index = buildPlayheadIndex([hit, activity]);

  assert.deepEqual(ids(eventsAtPlayhead(index, 1)), ['hit']);
  assert.deepEqual(eventsAtPlayhead(index, 1 + HIT_FLASH_SECONDS), []);
  assert.deepEqual(ids(eventsAtPlayhead(index, 2)), ['activity']);
  assert.deepEqual(eventsAtPlayhead(index, 4), []);
});

test('long activity stays active while short hits come and go', () => {
  const long = event('long', 0.5, { instrument: 'bass', event_type: 'note', duration: 10 });
  const hit = event('hit', 2);
  const index = buildPlayheadIndex([hit, long]);

  assert.deepEqual(ids(eventsAtPlayhead(index, 2)), ['long', 'hit']);
  assert.deepEqual(ids(eventsAtPlayhead(index, 5)), ['long']);
  assert.deepEqual(eventsAtPlayhead(index, 10.5), []);
});

test('simultaneous hits are returned in input order', () => {
  const hat = event('hat', 2, { event_type: 'hi_hat' });
  const kick = event('kick', 2);
  const index = buildPlayheadIndex([hat, kick]);

  assert.deepEqual(ids(eventsAtPlayhead(index, 2)), ['hat', 'kick']);
  assert.deepEqual(eventsAtPlayhead(index, 2 + HIT_FLASH_SECONDS), []);
});

test('future hits do not light before their timestamp', () => {
  const index = buildPlayheadIndex([event('hit', 1)]);
  assert.deepEqual(eventsAtPlayhead(index, 0.999999), []);
  assert.deepEqual(ids(eventsAtPlayhead(index, 1)), ['hit']);
});

test('rejected events and invalid timestamps are excluded', () => {
  const index = buildPlayheadIndex([
    event('rejected', 0, { review_status: 'rejected' }),
    event('negative', -1),
    event('nan', Number.NaN),
    event('infinite', Number.POSITIVE_INFINITY),
    event('valid', 0.1),
  ]);

  assert.deepEqual(ids(eventsAtPlayhead(index, 0.1)), ['valid']);
  for (const position of [-1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
    assert.deepEqual(eventsAtPlayhead(index, position), []);
  }
});

test('zero, negative, and nonfinite durations use the short flash', () => {
  const zero = event('zero', 1, { instrument: 'piano', event_type: 'note', duration: 0 });
  const invalid = event('invalid', 2, { instrument: 'piano', event_type: 'activity', duration: Number.NaN });
  const negative = event('negative', 3, { instrument: 'guitar', event_type: 'note', duration: -4 });
  const drum = event('drum', 4, { duration: 100 });
  const index = buildPlayheadIndex([zero, invalid, negative, drum]);

  for (const [id, time] of [['zero', 1], ['invalid', 2], ['negative', 3], ['drum', 4]] as const) {
    assert.deepEqual(ids(eventsAtPlayhead(index, time)), [id]);
    assert.deepEqual(eventsAtPlayhead(index, time + HIT_FLASH_SECONDS), []);
  }
});

test('seeking backward and replaying the start of a loop is deterministic', () => {
  const index = buildPlayheadIndex([event('loop-start', 0), event('overlap', 0.08)]);
  const firstLoop = eventsAtPlayhead(index, 0);
  assert.deepEqual(ids(eventsAtPlayhead(index, 0.1)), ['loop-start', 'overlap']);
  assert.deepEqual(eventsAtPlayhead(index, 1), []);
  assert.deepEqual(eventsAtPlayhead(index, 0), firstLoop);
  assert.deepEqual(eventsAtPlayhead(index, 0.1), [index.events[0], index.events[1]]);
});

test('index sorts stably, preserves event references, and leaves input untouched', () => {
  const later = event('later', 3);
  const tiedFirst = event('tied-first', 1);
  const earlier = event('earlier', 0);
  const tiedSecond = event('tied-second', 1);
  const input = [later, tiedFirst, earlier, tiedSecond];
  const snapshot = input.map((item) => ({ ...item }));
  const index = buildPlayheadIndex(input);

  assert.deepEqual(ids(index.events), ['earlier', 'tied-first', 'tied-second', 'later']);
  assert.equal(index.events[1], tiedFirst);
  assert.equal(index.events[2], tiedSecond);
  assert.deepEqual(input, snapshot);
});
