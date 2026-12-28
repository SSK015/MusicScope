import test from 'node:test';
import assert from 'node:assert/strict';
import type { EventItem, GridInfo } from '../src/types.ts';
import {
  buildBeatReferenceGrid,
  classifyDrumEvent,
  groupDrumEvents,
} from '../src/timelineHelpers.ts';

function event(id: string, eventType: string): EventItem {
  return { id, event_type: eventType } as EventItem;
}

test('drum event types map to separate visible rows without dropping unknown types', () => {
  const types = ['kick', 'snare', 'hi_hat', 'closed_hi_hat', 'open_hi_hat', 'crash', 'ride', 'tom', 'unknown', 'activity', 'custom-hit'];
  const events = types.map((eventType, index) => event('e' + index, eventType));
  const grouped = groupDrumEvents(events);
  assert.equal(Object.values(grouped).flat().length, events.length);
  assert.equal(classifyDrumEvent('kick'), 'kick');
  assert.equal(classifyDrumEvent('snare'), 'snare');
  assert.equal(classifyDrumEvent('closed_hi_hat'), 'hi_hat');
  assert.equal(classifyDrumEvent('open-hi-hat'), 'hi_hat');
  assert.equal(grouped.other.length, 3);
  assert.equal(grouped.unknown.length, 3);
});

test('unknown meter uses a clearly marked four-count reference anchored to predicted downbeat', () => {
  const beats = [0, 0.42, 0.86, 1.26, 1.68, 2.1, 2.52, 2.94, 3.36];
  const downbeats = [0.42, 2.1];
  const grid: GridInfo = { beats_per_bar: null, first_downbeat_index: null, source: 'unknown' };
  const before = { ...grid };
  const reference = buildBeatReferenceGrid(beats, downbeats, grid);
  assert.equal(reference.confirmed, false);
  assert.equal(reference.meter, 4);
  assert.equal(reference.anchorIndex, 1);
  assert.equal(reference.description, '4/4 reference count · meter and bar downbeats unconfirmed');
  assert.deepEqual(reference.barStartIndices, [1, 5]);
  assert.equal(reference.labels.find((label) => label.kind === 'beat' && label.beatIndex === 0), undefined);
  assert.equal(reference.labels.find((label) => label.kind === 'beat' && label.beatIndex === 1)?.text, '1');
  assert.equal(reference.labels.find((label) => label.kind === 'beat' && label.beatIndex === 4)?.text, '4');
  assert.equal(reference.labels.find((label) => label.kind === 'subdivision' && label.beatIndex === 1)?.text, '&');
  assert.deepEqual(grid, before);
});

test('confirmed three-four meter follows its human bar start and actual beat times', () => {
  const beats = [0, 0.5, 1, 1.5, 2, 2.5, 3];
  const grid: GridInfo = { beats_per_bar: 3, first_downbeat_index: 3, source: 'human' };
  const reference = buildBeatReferenceGrid(beats, [], grid);
  assert.equal(reference.confirmed, true);
  assert.equal(reference.description, '3/4 human-confirmed');
  assert.deepEqual(reference.barStartIndices, [3, 6]);
  assert.deepEqual(reference.labels.filter((label) => label.kind === 'beat').map((label) => label.text), ['1', '2', '3', '1']);
  assert.equal(reference.labels.find((label) => label.kind === 'subdivision' && label.beatIndex === 3)?.time, 1.75);
});
