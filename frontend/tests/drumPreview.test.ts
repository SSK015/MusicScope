import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildDrumPreviewManifest,
  DRUM_PREVIEW_VOICES,
  previewTrackKey,
  previewVoice,
  renderDrumPreview,
  type PreviewVoice,
} from '../src/drumPreview.ts';
import type { EventItem } from '../src/types.ts';

function event(
  id: string,
  eventType: string,
  timestamp: number,
  duration = 0.1,
  instrument: EventItem['instrument'] = 'drums',
): EventItem {
  return {
    id,
    timestamp,
    duration,
    instrument,
    event_type: eventType,
    beat_position: null,
    confidence: 1,
    confidence_kind: 'none',
    verified: false,
    source: 'model',
    original: null,
    method: 'test',
  };
}

test('preview voice metadata and track keys round trip only exact preview keys', () => {
  assert.deepEqual(
    DRUM_PREVIEW_VOICES.map((voice) => voice.key),
    ['kick', 'snare', 'hi_hat', 'other', 'unknown'],
  );
  for (const { key: voice } of DRUM_PREVIEW_VOICES) {
    assert.equal(previewTrackKey(voice), 'preview:' + voice);
    assert.equal(previewVoice(previewTrackKey(voice)), voice);
  }
  assert.equal(previewVoice('kick'), null);
  assert.equal(previewVoice('preview:kick:0'), null);
  assert.equal(previewVoice('preview:hi-hat'), null);
});

test('each voice starts at its event sample and preserves leading silence', () => {
  const sampleRate = 44_100;
  const timestamp = 0.12345;
  const cases: Array<{ voice: PreviewVoice; type: string }> = [
    { voice: 'kick', type: 'bass_drum' },
    { voice: 'snare', type: 'snare_drum' },
    { voice: 'hi_hat', type: 'open-hi-hat' },
    { voice: 'other', type: 'crash' },
    { voice: 'unknown', type: 'custom-hit' },
  ];

  for (const { voice, type } of cases) {
    const firstActiveSample = Math.ceil(timestamp * sampleRate - 1e-9);
    const pcm = renderDrumPreview(
      [event('hit-' + voice, type, timestamp)],
      voice,
      0,
      firstActiveSample + 256,
      sampleRate,
    );
    assert.ok(pcm.subarray(0, firstActiveSample).every((sample) => sample === 0), voice + ' has leading silence');
    assert.notEqual(pcm[firstActiveSample], 0, voice + ' begins at the event timestamp');
  }
});

test('rendering one voice ignores events in other voices', () => {
  const sampleRate = 44_100;
  const kick = event('kick-1', 'kick', 0.5);
  const snare = event('snare-1', 'snare', 0.5);
  const onlyKick = renderDrumPreview([kick], 'kick', 0, sampleRate, sampleRate);
  const mixedInputKick = renderDrumPreview([kick, snare], 'kick', 0, sampleRate, sampleRate);
  const onlySnare = renderDrumPreview([snare], 'snare', 0, sampleRate, sampleRate);

  assert.deepEqual(mixedInputKick, onlyKick);
  assert.notDeepEqual(onlySnare, onlyKick);
});

test('non-drum events do not create preview lanes or drum audio', () => {
  const sampleRate = 44_100;
  const kick = event('kick-1', 'kick', 0.5);
  const bassKick = event('bass-kick', 'kick', 0.5, 0.1, 'bass');
  const vocalActivity = event('vocal-activity', 'activity', 0.6, 0.1, 'vocals');
  const manifest = buildDrumPreviewManifest({
    id: 'mixed-result',
    duration: 2,
    revision: 1,
    events: [kick, bassKick, vocalActivity],
  });
  const drumOnly = renderDrumPreview([kick], 'kick', 0, sampleRate, sampleRate);
  const withNonDrums = renderDrumPreview([kick, bassKick, vocalActivity], 'kick', 0, sampleRate, sampleRate);
  const nonDrumUnknown = renderDrumPreview([vocalActivity], 'unknown', 0, sampleRate, sampleRate);

  assert.deepEqual(Object.keys(manifest.tracks), ['preview:kick']);
  assert.deepEqual(withNonDrums, drumOnly);
  assert.ok(nonDrumUnknown.every((sample) => sample === 0));
});

test('event tails crossing a segment boundary equal a continuous render', () => {
  const sampleRate = 44_100;
  const events = [event('boundary-snare', 'snare', 3.91, 0.01)];
  const continuous = renderDrumPreview(events, 'snare', 0, sampleRate * 8, sampleRate);
  const firstSegment = renderDrumPreview(events, 'snare', 0, sampleRate * 4, sampleRate);
  const secondSegment = renderDrumPreview(events, 'snare', 4, sampleRate * 4, sampleRate);
  const joined = new Float32Array(continuous.length);
  joined.set(firstSegment);
  joined.set(secondSegment, firstSegment.length);

  assert.deepEqual(joined, continuous);
  assert.ok(continuous.subarray(sampleRate * 4).some((sample) => sample !== 0));
});

test('replay is deterministic and percussive envelopes ignore event duration', () => {
  const sampleRate = 44_100;
  const shortEvent = event('same-hit', 'hi_hat', 0.25, 0);
  const longEvent = event('same-hit', 'hi_hat', 0.25, 4);
  const first = renderDrumPreview([shortEvent], 'hi_hat', 0, sampleRate, sampleRate);
  const replay = renderDrumPreview([shortEvent], 'hi_hat', 0, sampleRate, sampleRate);
  const durationEdited = renderDrumPreview([longEvent], 'hi_hat', 0, sampleRate, sampleRate);

  assert.deepEqual(replay, first);
  assert.deepEqual(durationEdited, first);
});

test('preview manifest includes populated lanes and covers the full song in four-second segments', () => {
  const duration = 9.25;
  const manifest = buildDrumPreviewManifest({
    id: 'job-a',
    duration,
    revision: 12,
    events: [
      event('kick-1', 'kick', 0.2),
      event('hat-1', 'closed_hi_hat', 1.1),
      event('unknown-1', 'custom-hit', 2.4),
    ],
  });

  assert.equal(manifest.version, 1);
  assert.equal(manifest.generation, 'drum-preview:job-a:12');
  assert.equal(manifest.sample_rate, 44_100);
  assert.equal(manifest.segment_seconds, 4);
  assert.equal(manifest.duration, duration);
  assert.deepEqual(Object.keys(manifest.tracks), ['preview:kick', 'preview:hi_hat', 'preview:unknown']);

  for (const track of Object.values(manifest.tracks)) {
    assert.deepEqual(track.segments.map((segment) => segment.start), [0, 4, 8]);
    assert.deepEqual(track.segments.map((segment) => segment.duration), [4, 4, 1.25]);
    assert.equal(track.segments.reduce((sum, segment) => sum + segment.duration, 0), duration);
    for (const segment of track.segments) {
      assert.equal(segment.offset, 0);
      assert.equal(segment.buffer_duration, segment.duration);
      assert.equal(segment.bytes, 0);
      assert.ok(segment.url.startsWith('internal:'));
    }
  }
});

test('zero-duration preview has no segments while retaining event lanes', () => {
  const manifest = buildDrumPreviewManifest({
    id: 'empty-song',
    duration: 0,
    revision: 0,
    events: [event('kick-1', 'kick', 0)],
  });

  assert.deepEqual(manifest.tracks, { 'preview:kick': { segments: [] } });
});

test('rejected hits stay in annotations but produce no preview lane or sound', () => {
  const accepted = { ...event('accepted-kick', 'kick', 0.1), review_status: 'accepted' as const };
  const rejected = { ...event('rejected-snare', 'snare', 0.2), review_status: 'rejected' as const };
  const manifest = buildDrumPreviewManifest({ id: 'reviewed', duration: 1, revision: 2, events: [accepted, rejected] });
  assert.deepEqual(Object.keys(manifest.tracks), ['preview:kick']);
  assert.ok(renderDrumPreview([rejected], 'snare', 0, 44_100, 44_100).every((sample) => sample === 0));
  const reset = { ...rejected, review_status: 'unreviewed' as const };
  assert.ok(renderDrumPreview([reset], 'snare', 0, 44_100, 44_100).some((sample) => sample !== 0));
  assert.deepEqual(buildDrumPreviewManifest({ id: 'all-rejected', duration: 1, revision: 3, events: [rejected] }).tracks, {});
});
