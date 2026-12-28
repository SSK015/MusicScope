import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AudioBufferCache,
  SegmentTransport,
  type LoopRange,
  type PlaybackManifest,
  type PlaybackSegment,
} from '../src/segmentTransport.ts';

type DecodedTag = { track: string; index: number };
type StartRecord = { when: number; offset: number; duration: number | undefined; tag: DecodedTag };

function delay(ms = 0): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitFor(predicate: () => boolean, label: string): Promise<void> {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (predicate()) return;
    await delay(2);
  }
  assert.fail('timed out waiting for ' + label);
}

function manifestFor(trackKeys: string[], duration = 32, segmentSeconds = 4): PlaybackManifest {
  const tracks: PlaybackManifest['tracks'] = {};
  for (const track of trackKeys) {
    const segments: PlaybackSegment[] = [];
    let index = 0;
    for (let start = 0; start < duration - 1e-6; start += segmentSeconds) {
      const playable = Math.min(segmentSeconds, duration - start);
      segments.push({
        index,
        start,
        duration: playable,
        offset: 0.1,
        buffer_duration: playable + 0.2,
        url: '/' + track + '/' + index,
        bytes: 1000,
      });
      index += 1;
    }
    tracks[track] = { segments };
  }
  return {
    version: 1,
    generation: 'test-generation',
    segment_seconds: segmentSeconds,
    sample_rate: 48000,
    duration,
    tracks,
  };
}

function decodedBuffer(track: string, index: number, duration = 4.2): AudioBuffer {
  return {
    duration,
    length: Math.ceil(duration * 48000),
    numberOfChannels: 2,
    sampleRate: 48000,
    track,
    index,
  } as unknown as AudioBuffer;
}

class FakeGain {
  gain = {
    value: 1,
    setTargetAtTime: (value: number) => { this.gain.value = value; },
  };
  connect(_node: unknown): unknown { return this; }
  disconnect(): void {}
}

class FakeSource {
  buffer: AudioBuffer | null = null;
  onended: (() => void) | null = null;
  private context: FakeContext;

  constructor(context: FakeContext) {
    this.context = context;
  }

  connect(_node: unknown): unknown { return this; }
  disconnect(): void {}
  stop(): void {}

  start(when: number, offset = 0, duration?: number): void {
    const tag = this.buffer as unknown as DecodedTag;
    this.context.starts.push({ when, offset, duration, tag: { track: tag.track, index: tag.index } });
  }
}

class FakeContext {
  currentTime = 0;
  sampleRate = 48000;
  destination = {};
  starts: StartRecord[] = [];

  createBufferSource(): AudioBufferSourceNode {
    return new FakeSource(this) as unknown as AudioBufferSourceNode;
  }

  createGain(): GainNode {
    return new FakeGain() as unknown as GainNode;
  }
}

function waveformBuffer(index: number): AudioBuffer {
  const left = new Float32Array(42);
  const right = new Float32Array(42);
  if (index === 0) {
    left[35] = 1;
    right[35] = 1;
    left[36] = 0.8;
    right[36] = -0.4;
  } else {
    left[0] = 1;
    right[0] = 1;
    left[1] = 0.6;
    right[1] = -0.2;
  }
  return {
    duration: 4.2,
    length: 42,
    numberOfChannels: 2,
    sampleRate: 10,
    track: 'drums',
    index,
    getChannelData: (channel: number) => channel === 0 ? left : right,
  } as unknown as AudioBuffer;
}

const noLoop: LoopRange = { enabled: false, start: 0, end: 32 };
const stemKeys = ['vocals', 'drums', 'bass', 'original'];

function makeTransport(
  tracks: string[],
  duration: number,
  loader: (track: string, segment: PlaybackSegment, signal: AbortSignal) => Promise<AudioBuffer>,
) {
  const context = new FakeContext();
  const cache = new AudioBufferCache(64 * 1024 * 1024, 4);
  const states: Array<{ buffering: boolean; readyTracks: number; totalTracks: number }> = [];
  const transport = new SegmentTransport({
    context: context as unknown as AudioContext,
    manifest: manifestFor(tracks, duration),
    keyPrefix: 'job:test-generation',
    cache,
    loader,
    onState: (snapshot) => states.push({
      buffering: snapshot.buffering,
      readyTracks: snapshot.readyTracks,
      totalTracks: snapshot.totalTracks,
    }),
  });
  return { context, cache, transport, states };
}

test('first aligned group starts four tracks together and fetches only the first two short segments', async () => {
  const tracks = stemKeys;
  const loads: Array<{ track: string; index: number }> = [];
  let active = 0;
  let maxActive = 0;
  const { context, cache, transport } = makeTransport(tracks, 40, async (track, segment) => {
    loads.push({ track, index: segment.index });
    active += 1;
    maxActive = Math.max(maxActive, active);
    await delay(1);
    active -= 1;
    return decodedBuffer(track, segment.index, segment.buffer_duration);
  });

  await transport.play(0, tracks, noLoop);
  await waitFor(() => context.starts.length >= tracks.length * 2, 'first two segment groups');
  const firstGroup = context.starts.slice(0, tracks.length);
  assert.equal(new Set(firstGroup.map((entry) => entry.when)).size, 1);
  assert.equal(new Set(firstGroup.map((entry) => entry.duration)).size, 1);
  assert.deepEqual(firstGroup.map((entry) => entry.tag.track), tracks);
  assert.ok(maxActive <= 4);
  assert.ok(loads.length < tracks.length * 10, 'must not fetch/decode the whole 40-second song');
  assert.ok(Math.max(...loads.map((entry) => entry.index)) <= 1);

  transport.dispose();
  cache.dispose();
});

test('pause and replay reuses cached decoded segments', async () => {
  const tracks = ['vocals', 'drums'];
  const loads: Array<{ track: string; index: number }> = [];
  const { context, cache, transport } = makeTransport(tracks, 24, async (track, segment) => {
    loads.push({ track, index: segment.index });
    return decodedBuffer(track, segment.index, segment.buffer_duration);
  });

  await transport.play(0, tracks, noLoop);
  await waitFor(() => context.starts.length >= 4, 'initial stems');
  const firstSegmentFetches = loads.filter((load) => load.index === 0).length;
  transport.pause();

  await transport.play(0, tracks, noLoop);
  await waitFor(() => context.starts.length >= 8, 'replayed stems');
  assert.equal(loads.filter((load) => load.index === 0).length, firstSegmentFetches);

  transport.dispose();
  cache.dispose();
});

test('switching original and stem modes does not clear the shared segment cache', async () => {
  const tracks = ['original', 'vocals', 'drums', 'bass'];
  const loads: Array<{ track: string; index: number }> = [];
  const { context, cache, transport } = makeTransport(tracks, 24, async (track, segment) => {
    loads.push({ track, index: segment.index });
    return decodedBuffer(track, segment.index, segment.buffer_duration);
  });
  const stems = ['vocals', 'drums', 'bass'];

  await transport.play(0, stems, noLoop);
  await waitFor(() => context.starts.length >= stems.length, 'first stem group');
  transport.setTrackKeys(['original']);
  await waitFor(() => context.starts.some((entry) => entry.tag.track === 'original'), 'original mode');
  transport.setTrackKeys(stems);
  await waitFor(() => context.starts.length >= stems.length * 2 + 2, 'return to stem mode');

  assert.equal(loads.filter((load) => load.track === 'vocals' && load.index === 0).length, 1);
  assert.equal(loads.filter((load) => load.track === 'drums' && load.index === 0).length, 1);
  assert.equal(loads.filter((load) => load.track === 'bass' && load.index === 0).length, 1);
  assert.equal(loads.filter((load) => load.track === 'original' && load.index === 0).length, 1);

  transport.dispose();
  cache.dispose();
});

test('a stale pending segment after a rapid seek never starts', async () => {
  const tracks = stemKeys;
  const pending = new Map<string, { promise: Promise<AudioBuffer>; resolve: (buffer: AudioBuffer) => void }>();
  const loads: Array<{ track: string; index: number }> = [];
  const { context, cache, transport } = makeTransport(tracks, 32, async (track, segment) => {
    loads.push({ track, index: segment.index });
    if (segment.index === 0) {
      let resolve!: (buffer: AudioBuffer) => void;
      const promise = new Promise<AudioBuffer>((done) => { resolve = done; });
      pending.set(track, { promise, resolve });
      return promise;
    }
    return decodedBuffer(track, segment.index, segment.buffer_duration);
  });

  const initial = transport.play(0, tracks, noLoop);
  await waitFor(() => pending.size === tracks.length, 'pending initial segment');
  const seeked = transport.seek(8, 80);
  assert.equal(await initial, false);
  await delay(2);
  for (const track of tracks) {
    pending.get(track)!.resolve(decodedBuffer(track, 0, 4.2));
  }
  await delay(12);
  assert.equal(context.starts.length, 0, 'stale load must not start before seek debounce');
  assert.equal(await seeked, true);
  await waitFor(() => context.starts.length >= tracks.length, 'seek target group');
  assert.ok(context.starts.every((entry) => entry.tag.index === 2));
  assert.ok(context.starts.every((entry) => entry.tag.index !== 0));

  transport.dispose();
  cache.dispose();
});

test('loop wraps across a segment boundary and supports a loop shorter than one segment', async () => {
  const { context, cache, transport } = makeTransport(['vocals'], 12, async (track, segment) =>
    decodedBuffer(track, segment.index, segment.buffer_duration));

  await transport.play(3.5, ['vocals'], { enabled: true, start: 3.5, end: 5.5 });
  await waitFor(() => context.starts.length >= 3, 'loop across a segment boundary');
  assert.deepEqual(context.starts.slice(0, 3).map((entry) => entry.tag.index), [0, 1, 0]);
  assert.deepEqual(context.starts.slice(0, 3).map((entry) => Number(entry.duration?.toFixed(3))), [0.5, 1.5, 0.5]);
  assert.ok(Math.abs(context.starts[0].offset - 3.6) < 0.001);
  assert.ok(Math.abs(context.starts[1].offset - 0.1) < 0.001);

  transport.dispose();
  cache.dispose();

  const short = makeTransport(['vocals'], 12, async (track, segment) =>
    decodedBuffer(track, segment.index, segment.buffer_duration));
  await short.transport.play(1, ['vocals'], { enabled: true, start: 1, end: 2 });
  await waitFor(() => short.context.starts.length >= 3, 'short loop inside one segment');
  assert.deepEqual(short.context.starts.slice(0, 3).map((entry) => entry.tag.index), [0, 0, 0]);
  assert.deepEqual(short.context.starts.slice(0, 3).map((entry) => Number(entry.duration?.toFixed(3))), [1, 1, 1]);
  assert.ok(short.context.starts.slice(0, 3).every((entry) => Math.abs(entry.offset - 1.1) < 0.001));

  short.transport.dispose();
  short.cache.dispose();
});

test('swipe waveform samples only intersecting decoded segments, respects offsets, and shares cache with loop playback', async () => {
  const loads: number[] = [];
  const { context, cache, transport } = makeTransport(['drums'], 12, async (_track, segment) => {
    loads.push(segment.index);
    return waveformBuffer(segment.index);
  });
  const range = { start: 3.5, end: 5.5 };
  const waveform = await transport.getWaveform('drums', range, 4);
  assert.equal(waveform.length, 4);
  assert.ok(Math.abs(waveform[0] - 0.8) < 0.001, 'discard pre-window samples and preserve antiphase channel peaks');
  assert.deepEqual(waveform.map((value) => Number(value.toFixed(3))), [0.8, 0.6, 0, 0], 'aggregate absolute peaks across channels');
  assert.deepEqual(waveform.slice(2), [0, 0]);
  assert.deepEqual(loads, [0, 1], 'do not load segments outside the requested window');

  await transport.getWaveform('drums', range, 4);
  assert.deepEqual(loads, [0, 1], 'reuse decoded buffers for a repeated waveform request');
  await transport.play(range.start, ['drums'], { enabled: true, ...range }, new Set(), new Set());
  await waitFor(() => context.starts.length >= 3, 'swipe loop across the segment boundary');
  assert.deepEqual(context.starts.slice(0, 3).map((entry) => entry.tag.index), [0, 1, 0]);
  assert.deepEqual(context.starts.slice(0, 3).map((entry) => Number(entry.duration?.toFixed(3))), [0.5, 1.5, 0.5]);
  assert.ok(context.starts.slice(0, 3).every((entry) => entry.tag.track === 'drums'));
  assert.deepEqual(loads, [0, 1], 'loop playback reuses the waveform cache');

  transport.dispose();
  cache.dispose();
});

test('waveform reads another manifest through the live transport cache without stopping playback', async () => {
  const loads: Array<{ track: string; index: number }> = [];
  const { context, cache, transport } = makeTransport(['original'], 12, async (track, segment) => {
    loads.push({ track, index: segment.index });
    return track === 'drums'
      ? waveformBuffer(segment.index)
      : decodedBuffer(track, segment.index, segment.buffer_duration);
  });

  await transport.play(0, ['original'], noLoop);
  await waitFor(() => context.starts.some((entry) => entry.tag.track === 'original'), 'ordinary original playback');
  const drumManifest = manifestFor(['drums'], 12);
  drumManifest.generation = 'waveform-generation';
  const waveform = await transport.getWaveform(
    'drums',
    { start: 3.5, end: 5.5 },
    4,
    drumManifest,
    'job:waveform-generation',
  );
  assert.ok(waveform.some((amplitude) => amplitude > 0));
  assert.equal(transport.getSnapshot().playing, true, 'read-only waveform sampling keeps ordinary playback active');
  assert.deepEqual(loads.filter((load) => load.track === 'drums').map((load) => load.index), [0, 1]);

  transport.dispose();
  cache.dispose();
});

test('nearby full-track waveform windows retain an oversized drum buffer until clear or dispose', async () => {
  const duration = 194;
  const segmentFor = (track: string): PlaybackSegment => ({
    index: 0,
    start: 0,
    duration,
    offset: 0,
    buffer_duration: duration,
    url: '/' + track,
    bytes: 0,
  });
  const manifestForTrack = (track: string): PlaybackManifest => ({
    version: 1,
    generation: 'legacy-full-track',
    segment_seconds: duration,
    sample_rate: 44100,
    duration,
    tracks: { [track]: { segments: [segmentFor(track)] } },
  });
  const context = new FakeContext();
  const cache = new AudioBufferCache(64, 2);
  const channelLength = 100_000;
  const channels = [
    new Float32Array(channelLength).fill(0.25),
    new Float32Array(channelLength).fill(-0.25),
  ];
  const drumBuffer = {
    duration,
    length: duration * 44100,
    numberOfChannels: 2,
    sampleRate: 44100,
    getChannelData: (channel: number) => channels[channel],
  } as unknown as AudioBuffer;
  let drumLoads = 0;
  const transport = new SegmentTransport({
    context: context as unknown as AudioContext,
    manifest: manifestForTrack('original'),
    keyPrefix: 'job:legacy-full-track',
    cache,
    loader: async (track, _segment) => {
      if (track === 'drums') {
        drumLoads += 1;
        return drumBuffer;
      }
      return decodedBuffer(track, 0, duration);
    },
    onState: () => {},
  });

  await transport.play(0, ['original'], { enabled: false, start: 0, end: duration });
  await waitFor(() => context.starts.some((entry) => entry.tag.track === 'original'), 'pinned original playback');
  const drumManifest = manifestForTrack('drums');
  const first = await transport.getWaveform('drums', { start: 1, end: 1.5 }, 8, drumManifest, 'job:legacy-full-track');
  const nearby = await transport.getWaveform('drums', { start: 1.1, end: 1.6 }, 8, drumManifest, 'job:legacy-full-track');
  assert.ok(first.some((amplitude) => amplitude > 0));
  assert.ok(nearby.some((amplitude) => amplitude > 0));
  assert.equal(drumLoads, 1, 'the waveform lease keeps the over-budget decoded full track cached');
  assert.equal(transport.getSnapshot().playing, true, 'original playback remains pinned and active');

  const originalBytes = duration * 48000 * 2 * Float32Array.BYTES_PER_ELEMENT;
  transport.clearWaveform();
  assert.equal(cache.bytes, originalBytes, 'clear releases the drum lease while preserving active original audio');
  assert.equal(cache.cachedCount, 1);

  await transport.getWaveform('drums', { start: 1, end: 1.5 }, 8, drumManifest, 'job:legacy-full-track');
  assert.equal(drumLoads, 2, 'a cleared window can be evicted and is fetched again if needed');
  transport.dispose();
  assert.equal(cache.bytes, 0, 'dispose releases waveform and scheduled-playback pins');
  assert.equal(cache.cachedCount, 0);
  cache.dispose();
});

test('cancelled pending waveform reads release temporary cache pins when decoding finishes', async () => {
  const context = new FakeContext();
  const cache = new AudioBufferCache(1, 1);
  let resolveLoad: ((buffer: AudioBuffer) => void) | undefined;
  const transport = new SegmentTransport({
    context: context as unknown as AudioContext,
    manifest: manifestFor(['drums'], 12),
    keyPrefix: 'job:test-generation',
    cache,
    loader: async () => new Promise<AudioBuffer>((resolve) => { resolveLoad = resolve; }),
    onState: () => {},
  });

  const pending = transport.getWaveform('drums', { start: 1, end: 2 }, 4);
  await waitFor(() => resolveLoad !== undefined, 'pending waveform decode');
  transport.clearWaveform();
  resolveLoad!(waveformBuffer(0));
  await assert.rejects(pending, { name: 'AbortError' });
  assert.equal(cache.bytes, 0, 'cancelled unpinned decode is evicted once it completes');
  assert.equal(cache.cachedCount, 0);

  transport.dispose();
  cache.dispose();
});

test('waveform decode errors release temporary cache pins', async () => {
  const context = new FakeContext();
  const cache = new AudioBufferCache(1, 1);
  const transport = new SegmentTransport({
    context: context as unknown as AudioContext,
    manifest: manifestFor(['drums'], 12),
    keyPrefix: 'job:test-generation',
    cache,
    loader: async () => { throw new Error('decode failed'); },
    onState: () => {},
  });

  await assert.rejects(transport.getWaveform('drums', { start: 1, end: 2 }, 4), /decode failed/);
  assert.equal(cache.bytes, 0);
  assert.equal(cache.cachedCount, 0);
  transport.dispose();
  cache.dispose();
});

test('a delayed segment in one stem freezes the whole aligned group', async () => {
  const tracks = ['vocals', 'drums'];
  let resolveDrumsSecond: ((buffer: AudioBuffer) => void) | undefined;
  const { context, cache, transport } = makeTransport(tracks, 12, async (track, segment) => {
    if (track === 'drums' && segment.index === 1) {
      return new Promise<AudioBuffer>((resolve) => { resolveDrumsSecond = resolve; });
    }
    return decodedBuffer(track, segment.index, segment.buffer_duration);
  });

  await transport.play(0, tracks, noLoop);
  await waitFor(() => context.starts.length === 2, 'first aligned two-stem group');
  await waitFor(() => resolveDrumsSecond !== undefined, 'delayed drum segment request');
  await waitFor(() => transport.getSnapshot().readyTracks === 1, 'vocal segment ready before drums');
  assert.deepEqual(context.starts.slice(0, 2).map((entry) => entry.tag.track), tracks);
  assert.equal(context.starts[0].when, context.starts[1].when);

  context.currentTime = 3.8;
  assert.ok(Math.abs(transport.tick().position - 3.74) < 0.02);
  context.currentTime = 4.2;
  const stalled = transport.tick();
  assert.equal(stalled.buffering, true);
  assert.equal(stalled.position, 4);
  assert.equal(stalled.readyTracks, 1);
  assert.equal(stalled.totalTracks, 2);
  assert.equal(context.starts.length, 2, 'vocals must not start ahead of the delayed drums');

  resolveDrumsSecond!(decodedBuffer('drums', 1, 4.2));
  await waitFor(() => context.starts.length >= 4, 'resumed aligned group');
  const resumed = context.starts.slice(2, 4);
  assert.deepEqual(resumed.map((entry) => entry.tag.track), tracks);
  assert.ok(resumed.every((entry) => entry.tag.index === 1));
  assert.equal(resumed[0].when, resumed[1].when);

  const scheduled = transport.tick();
  assert.equal(scheduled.buffering, false);
  assert.equal(scheduled.position, 4);
  context.currentTime = 4.5;
  assert.ok(Math.abs(transport.tick().position - 4.24) < 0.02);

  transport.dispose();
  cache.dispose();
});
