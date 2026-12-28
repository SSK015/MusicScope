import test from 'node:test';
import assert from 'node:assert/strict';
import { auditionWindow } from '../src/audition.ts';
import { AudioBufferCache, SegmentTransport } from '../src/segmentTransport.ts';
import type { PlaybackManifest, PlaybackSegment } from '../src/segmentTransport.ts';

test('audition window retains drum attack, caps long activities and clamps song edges', () => {
  assert.deepEqual(auditionWindow({ timestamp: 4, duration: 0.1, instrument: 'drums' }, 12), { start: 3.92, end: 4.65 });
  assert.deepEqual(auditionWindow({ timestamp: 0, duration: 0.1, instrument: 'drums' }, 12), { start: 0, end: 0.65 });
  const activity = auditionWindow({ timestamp: 5, duration: 50, instrument: 'vocals' }, 12);
  assert.equal(activity.end - activity.start, 3);
  assert.equal(auditionWindow({ timestamp: 11.9, duration: 2, instrument: 'bass' }, 12).end, 12);
  assert.throws(() => auditionWindow({ timestamp: 1, duration: 1, instrument: 'drums' }, 0));
});

type Start = { index: number; when: number; offset: number; duration: number };
const flush = () => new Promise<void>((resolve) => setImmediate(resolve));
async function until(condition: () => boolean) {
  for (let n = 0; n < 30 && !condition(); n++) await flush();
  assert.ok(condition());
}
function fixture(loader?: (segment: PlaybackSegment) => Promise<AudioBuffer>) {
  const starts: Start[] = [], loads: number[] = [];
  const context = {
    currentTime: 0, sampleRate: 48000, destination: {},
    createGain: () => ({ gain: { value: 1, setTargetAtTime() {} }, connect() {}, disconnect() {} }),
    createBufferSource: () => {
      const source = { buffer: null as (AudioBuffer & { index: number }) | null, onended: null,
        connect() {}, disconnect() {}, stop() {},
        start(when: number, offset: number, duration: number) { starts.push({ index: source.buffer!.index, when, offset, duration }); } };
      return source;
    },
  };
  const manifest: PlaybackManifest = { version: 1, generation: 'fixture', duration: 12, segment_seconds: 4, sample_rate: 44100,
    tracks: { drums: { segments: [0, 1, 2].map((index) => ({
      index, start: index * 4, duration: 4, offset: 0.1, buffer_duration: 4.2, bytes: 10, url: '/' + index,
    })) } } };
  const decoded = (segment: PlaybackSegment) => ({ duration: segment.buffer_duration, sampleRate: 48000,
    length: 201600, numberOfChannels: 2, index: segment.index }) as unknown as AudioBuffer;
  const cache = new AudioBufferCache();
  const transport = new SegmentTransport({ context: context as unknown as AudioContext,
    manifest, keyPrefix: 'fixture', cache, onState() {}, loader: async (_track, segment) => {
      loads.push(segment.index);
      return loader ? loader(segment) : decoded(segment);
    } });
  return { context, starts, loads, decoded, cache, transport };
}

test('one-shot audition crosses a segment boundary and stops at the exact clip end', async () => {
  const f = fixture();
  await f.transport.playRange(3.92, 4.65, ['drums']);
  await until(() => f.starts.length === 2);
  assert.deepEqual(f.loads, [0, 1]);
  assert.ok(Math.abs(f.starts[0].duration - 0.08) < 1e-8);
  assert.ok(Math.abs(f.starts[1].duration - 0.65) < 1e-8);
  assert.ok(Math.abs(f.starts[1].when - f.starts[0].when - f.starts[0].duration) < 1e-8);
  assert.ok(Math.abs(f.starts[1].offset - 0.1) < 1e-8);
  f.context.currentTime = 2;
  const ended = f.transport.tick();
  assert.equal(ended.playing, false);
  assert.equal(ended.position, 4.65);
  assert.equal(f.starts.length, 2);
  // Normal playback must not inherit the previous audition's stopping point.
  await f.transport.play(4.65, ['drums'], { enabled: false, start: 0, end: 12 });
  await until(() => f.starts.length >= 4);
  assert.equal(f.starts[3].index, 2);
  f.transport.dispose(); f.cache.dispose();
});

test('a newer event cancels a pending audition without aborting the reusable cache', async () => {
  let resolveOld!: (buffer: AudioBuffer) => void;
  const f = fixture(async (segment) => {
    if (segment.index === 0) return new Promise((resolve) => { resolveOld = resolve; });
    return f.decoded(segment);
  });
  const old = f.transport.playRange(0.92, 1.65, ['drums']);
  await until(() => !!resolveOld);
  await f.transport.playRange(8.92, 9.65, ['drums']);
  assert.equal(await old, false);
  resolveOld(f.decoded({ index: 0, buffer_duration: 4.2 } as PlaybackSegment));
  await flush(); await flush();
  assert.deepEqual(f.starts.map((s) => s.index), [2]);
  f.transport.pause();
  await f.transport.playRange(0.92, 1.65, ['drums']);
  assert.equal(f.loads.filter((i) => i === 0).length, 1);
  f.transport.dispose(); f.cache.dispose();
});
