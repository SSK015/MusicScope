import test from 'node:test';
import assert from 'node:assert/strict';
import {
  beatGridDetail,
  groupHits,
  isUncertain,
  LOW_CONFIDENCE_THRESHOLD,
  nextUncertain,
} from '../src/reviewTimeline.ts';

interface Hit {
  id: string;
  timestamp: number;
}
interface ReviewHit extends Hit {
  confidence?: number | null;
  verified: boolean;
}

test('groupHits sorts stably without mutating the input', () => {
  const hits: Hit[] = [
    { id: 'later', timestamp: 2 },
    { id: 'same-a', timestamp: 1 },
    { id: 'same-b', timestamp: 1 },
  ];
  const originalOrder = [...hits];

  const groups = groupHits(hits, 10);

  assert.deepEqual(groups.flat().map((hit) => hit.id), ['same-a', 'same-b', 'later']);
  assert.deepEqual(hits, originalOrder);
  assert.equal(groups[0][0], hits[1]);
  assert.equal(groups[0][1], hits[2]);
});

test('groupHits clusters adjacent hits below the spacing, including duplicates', () => {
  const hits: Hit[] = [
    { id: 'zero', timestamp: 0 },
    { id: 'duplicate', timestamp: 0 },
    { id: 'five', timestamp: 5 },
    { id: 'ten', timestamp: 10 },
    { id: 'sixteen', timestamp: 16 },
  ];

  const groups = groupHits(hits, 1);

  assert.deepEqual(groups.map((group) => group.map((hit) => hit.id)), [
    ['zero', 'duplicate', 'five', 'ten'],
    ['sixteen'],
  ]);
});

test('groupHits supports custom spacing and keeps invalid timestamps separate', () => {
  const hits: Hit[] = [
    { id: 'near', timestamp: 3.9 },
    { id: 'start', timestamp: 0 },
    { id: 'invalid', timestamp: Number.NaN },
  ];

  const groups = groupHits(hits, 1, 4);

  assert.deepEqual(groups.map((group) => group.map((hit) => hit.id)), [
    ['start', 'near'],
    ['invalid'],
  ]);
});

test('groupHits returns sorted singletons when the scale is invalid', () => {
  const hits: Hit[] = [
    { id: 'later', timestamp: 1 },
    { id: 'earlier', timestamp: 0 },
  ];

  for (const pixelsPerSecond of [0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
    assert.deepEqual(
      groupHits(hits, pixelsPerSecond).map((group) => group.map((hit) => hit.id)),
      [['earlier'], ['later']],
    );
  }
});

test('beatGridDetail progressively reveals beats, eighths, and counts at documented density', () => {
  const beats = [0, 1, 2, 3];

  assert.deepEqual(beatGridDetail(beats, 12), {
    showBeats: true,
    showEighths: false,
    showCounts: false,
  });
  assert.deepEqual(beatGridDetail(beats, 24), {
    showBeats: true,
    showEighths: true,
    showCounts: false,
  });
  assert.deepEqual(beatGridDetail(beats, 36), {
    showBeats: true,
    showEighths: true,
    showCounts: true,
  });
});

test('beatGridDetail hides details when beat spacing or scale is invalid', () => {
  const hidden = { showBeats: false, showEighths: false, showCounts: false };

  assert.deepEqual(beatGridDetail([], 36), hidden);
  assert.deepEqual(beatGridDetail([0], 36), hidden);
  assert.deepEqual(beatGridDetail([0, 1], 0), hidden);
  assert.deepEqual(beatGridDetail([0, 1], Number.NaN), hidden);
});

test('isUncertain uses a known finite score in the low-confidence range', () => {
  assert.equal(LOW_CONFIDENCE_THRESHOLD, 0.6);
  assert.equal(isUncertain({ verified: false, confidence: 0 }), true);
  assert.equal(isUncertain({ verified: false, confidence: 0.5 }), true);
  assert.equal(isUncertain({ verified: false, confidence: 0.599999 }), true);
  assert.equal(isUncertain({ verified: false, confidence: LOW_CONFIDENCE_THRESHOLD }), false);
  assert.equal(isUncertain({ verified: false, confidence: 0.8 }), false);
  assert.equal(isUncertain({ verified: false, confidence: -0.01 }), false);
  assert.equal(isUncertain({ verified: false, confidence: Number.NaN }), false);
  assert.equal(isUncertain({ verified: false, confidence: Number.POSITIVE_INFINITY }), false);
  assert.equal(isUncertain({ verified: false, confidence: null }), false);
  assert.equal(isUncertain({ verified: false }), false);
  assert.equal(isUncertain({ verified: false, confidence: undefined }), false);
  assert.equal(isUncertain({ verified: true, confidence: 0.2 }), false);
});

test('nextUncertain selects the next eligible event in chronological order', () => {
  const events: ReviewHit[] = [
    { id: 'later-verified', timestamp: 3, confidence: 0.1, verified: true },
    { id: 'unknown-score', timestamp: 0.5, verified: false },
    { id: 'later-uncertain', timestamp: 2, confidence: 0.4, verified: false },
    { id: 'earlier-uncertain', timestamp: 1, confidence: 0.2, verified: false },
  ];
  assert.equal(nextUncertain(events, 0.2)?.id, 'earlier-uncertain');
  assert.equal(nextUncertain(events, 1)?.id, 'later-uncertain');
  assert.equal(nextUncertain(events, 2)?.id, 'earlier-uncertain');
});

test('nextUncertain requires more than one millisecond after the playhead', () => {
  const events: ReviewHit[] = [
    { id: 'at-epsilon', timestamp: 0.001, confidence: 0.2, verified: false },
    { id: 'past-epsilon', timestamp: 0.002, confidence: 0.2, verified: false },
  ];
  assert.equal(nextUncertain(events, 0)?.id, 'past-epsilon');
});

test('nextUncertain visits simultaneous events in stable order using currentId', () => {
  const events: ReviewHit[] = [
    { id: 'same-first', timestamp: 1, confidence: 0.2, verified: false },
    { id: 'same-second', timestamp: 1, confidence: 0.3, verified: false },
    { id: 'later', timestamp: 2, confidence: 0.1, verified: false },
  ];
  assert.equal(nextUncertain(events, 1, 'same-first')?.id, 'same-second');
  assert.equal(nextUncertain(events, 1, 'same-second')?.id, 'later');
});

test('nextUncertain wraps to the first uncertain event and returns null when empty', () => {
  const events: ReviewHit[] = [
    { id: 'later', timestamp: 2, confidence: 0.2, verified: false },
    { id: 'earlier', timestamp: 1, confidence: 0.2, verified: false },
  ];
  assert.equal(nextUncertain(events, 2, 'later')?.id, 'earlier');
  assert.equal(nextUncertain([], 0), null);
  assert.equal(nextUncertain([
    { id: 'verified', timestamp: 1, confidence: 0.1, verified: true },
  ], 0), null);
});
