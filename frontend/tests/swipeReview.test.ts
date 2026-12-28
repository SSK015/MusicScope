import test from 'node:test';
import assert from 'node:assert/strict';
import type { AnalysisResult, EventItem } from '../src/types.ts';
import {
  DEFAULT_REVIEW_THRESHOLD,
  highConfidenceCandidates,
  normalizeReviewThreshold,
  reviewProgress,
  reviewQueue,
  reviewScore,
  reviewStatus,
} from '../src/reviewWorkflow.ts';
import {
  buildSwipeQueue,
  canRestoreSwipe,
  completeSwipeUndo,
  peekSwipeUndo,
  rememberSwipe,
  statusDecision,
  swipeLaneCounts,
} from '../src/swipeReview.ts';
import { beatWindow, buildPatternGrid, classifyPatternOutlier, patternPosition } from '../src/patternGrid.ts';

function event(
  id: string,
  timestamp: number,
  eventType = 'kick',
  overrides: Partial<EventItem> = {},
): EventItem {
  return {
    id,
    timestamp,
    duration: 0.12,
    instrument: 'drums',
    event_type: eventType,
    beat_position: null,
    confidence: 0.25,
    confidence_kind: 'model',
    verified: false,
    source: 'model',
    original: null,
    method: 'test',
    ...overrides,
  };
}

function result(events: EventItem[]): AnalysisResult {
  return {
    schema_version: 1,
    id: 'test-job',
    filename: 'test.wav',
    duration: 4,
    sample_rate: 44100,
    revision: 1,
    bpm: 120,
    beats: [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5],
    downbeats: [0, 2],
    time_signature: '4/4',
    grid: { beats_per_bar: 4, first_downbeat_index: 0, source: 'human' },
    tracks: [],
    events,
    warnings: [],
    provenance: {},
    waveform: [],
  };
}

test('review workflow handles legacy status, score fallback, and threshold boundaries', () => {
  assert.equal(DEFAULT_REVIEW_THRESHOLD, 0.6);
  assert.equal(normalizeReviewThreshold(Number.NaN), 0.6);
  assert.equal(normalizeReviewThreshold(-1), 0);
  assert.equal(normalizeReviewThreshold(2), 1);
  assert.equal(reviewStatus(event('legacy-kept', 0, 'kick', { verified: true })), 'accepted');
  assert.equal(reviewStatus(event('explicit-open', 0, 'kick', { verified: true, review_status: 'unreviewed' })), 'unreviewed');

  const low = event('low', 0.2, 'kick', { confidence: null, original: { confidence: 0.2 } });
  const atCutoff = event('cutoff', 0.3, 'snare', { confidence: 0.6 });
  const accepted = event('accepted', 0.4, 'kick', { review_status: 'accepted', confidence: 0.1 });
  assert.equal(reviewScore(low), 0.2);
  assert.deepEqual(reviewQueue([low, atCutoff, accepted], 0.6).map((item) => item.id), ['low']);
  assert.deepEqual(highConfidenceCandidates([low, atCutoff, accepted], 0.6).map((item) => item.id), ['cutoff']);
  assert.deepEqual(reviewProgress([low, accepted], 0.6), {
    total: 2, reviewed: 1, accepted: 1, rejected: 0, remaining: 1,
  });
});

test('swipe queue sorts stably and applies lane, step, and skip filters', () => {
  const hits = [
    event('kick-later', 2, 'kick'),
    event('snare-first', 1, 'snare'),
    event('hat-high-score', 0.5, 'closed_hi_hat', { confidence: 0.9 }),
    event('kick-accepted', 0, 'kick', { review_status: 'accepted' }),
  ];
  assert.deepEqual(buildSwipeQueue(hits, 0.6).map((item) => item.id), ['snare-first', 'kick-later']);

  const positions = new Map([
    ['kick-later', { lane: 'kick' as const, step: 4 }],
    ['snare-first', { lane: 'snare' as const, step: 2 }],
  ]);
  const queue = buildSwipeQueue(hits, 0.6, {
    lane: 'kick',
    step: { lane: 'kick', step: 4 },
    positions,
    skipped: new Set(['kick-later']),
  });
  assert.deepEqual(queue, []);
  assert.deepEqual(swipeLaneCounts(buildSwipeQueue(hits, 0.6)), {
    kick: 1, snare: 1, hi_hat: 0, other: 0, unknown: 0,
  });
});

test('undo history restores a prior event status and removes a completed entry', () => {
  const entry = {
    kind: 'decision' as const,
    ids: ['hit'],
    cardId: 'hit',
    timestamp: 1,
    previousStatus: 'unreviewed' as const,
    threshold: 0.6,
    lane: 'all' as const,
    step: null,
  };
  const history = rememberSwipe([], entry);
  assert.equal(peekSwipeUndo(history), history[0]);
  assert.equal(statusDecision(entry.previousStatus), 'reset');
  assert.equal(canRestoreSwipe([event('hit', 1, 'kick', { review_status: 'rejected' })], entry), true);
  assert.equal(canRestoreSwipe([event('hit', 1, 'kick', { review_status: 'unreviewed' })], entry), false);
  assert.deepEqual(completeSwipeUndo(history, history[0]), []);
});

test('rhythm grid maps hits to sixteenth steps and builds a loop-safe beat window', () => {
  const analysis = result([
    event('kick-bar-one', 0, 'kick'),
    event('kick-bar-two', 2, 'kick'),
    event('rejected-snare', 1, 'snare', { review_status: 'rejected' }),
  ]);
  const model = buildPatternGrid(analysis);
  assert.equal(model.available, true);
  assert.equal(model.meter, 4);
  assert.equal(model.barCount, 2);
  assert.deepEqual(model.hits.get('kick-bar-one'), { bar: 0, step: 0, lane: 'kick' });
  assert.equal(model.hits.has('rejected-snare'), false);
  assert.deepEqual(model.cells.get('kick:0'), {
    lane: 'kick', step: 0, eventCount: 2, hitBarCount: 2, eligibleBarCount: 2, rate: 1, rare: false, common: true,
  });
  assert.deepEqual(patternPosition(model, 1), { bar: 0, step: 8, phase: 0.5 });
  assert.deepEqual(beatWindow(analysis, 0.5), { start: 0, end: 1 });
  assert.deepEqual(classifyPatternOutlier({ rate: 0.05, hitBarCount: 1, eligibleBarCount: 20 }), {
    rare: true, common: false, deviation: null, isOutlier: true,
  });
});
