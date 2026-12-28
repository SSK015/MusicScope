import test from 'node:test';
import assert from 'node:assert/strict';
import { AudioBufferCache } from '../src/segmentTransport.ts';

function buffer(frames = 4): AudioBuffer {
  return { length: frames, numberOfChannels: 1, duration: frames / 44100 } as AudioBuffer;
}
const flush = () => new Promise<void>((resolve) => setImmediate(resolve));

test('LRU limits decoded bytes while preserving pinned active audio', async () => {
  const cache = new AudioBufferCache(32, 2);
  let reloads = 0;
  cache.pin('active');
  const active = await cache.getOrLoad('active', async () => buffer());
  await cache.getOrLoad('old', async () => { reloads++; return buffer(); });
  await cache.getOrLoad('new', async () => buffer());
  assert.equal(cache.bytes, 32);
  assert.equal(cache.cachedCount, 2);
  assert.equal(await cache.getOrLoad('active', async () => { throw Error('active was evicted'); }), active);
  await cache.getOrLoad('old', async () => { reloads++; return buffer(); });
  assert.equal(reloads, 2);
  assert.equal(cache.bytes, 32);
  cache.unpin('active');
  cache.dispose();
  assert.equal(cache.bytes, 0);
});

test('concurrency ceiling includes queued requests and duplicate loads share work', async () => {
  const cache = new AudioBufferCache(1024, 2);
  const resolvers: Array<() => void> = [];
  let calls = 0, active = 0, peak = 0;
  const loader = async () => {
    calls++; active++; peak = Math.max(peak, active);
    await new Promise<void>((resolve) => resolvers.push(resolve));
    active--;
    return buffer();
  };
  const duplicateA = cache.getOrLoad('a', loader);
  const duplicateB = cache.getOrLoad('a', loader);
  const others = ['b', 'c', 'd'].map((key) => cache.getOrLoad(key, loader));
  await flush();
  assert.equal(calls, 2);
  assert.equal(active, 2);
  while (calls < 4 || active > 0) {
    const resolve = resolvers.shift();
    assert.ok(resolve);
    resolve();
    await flush();
    assert.ok(active <= 2);
  }
  const [a, b] = await Promise.all([duplicateA, duplicateB, ...others]);
  assert.equal(a, b);
  assert.equal(calls, 4);
  assert.equal(peak, 2);
  cache.dispose();
});

test('disposing a song aborts active fetches and rejects queued fetches', async () => {
  const cache = new AudioBufferCache(1024, 1);
  let aborted = false, queuedStarted = false;
  const first = cache.getOrLoad('first', (signal) => new Promise((_resolve, reject) => {
    signal.addEventListener('abort', () => { aborted = true; reject(new DOMException('cancelled', 'AbortError')); });
  }));
  const queued = cache.getOrLoad('queued', async () => { queuedStarted = true; return buffer(); });
  const settled = Promise.allSettled([first, queued]);
  await flush();
  cache.dispose();
  assert.deepEqual((await settled).map((r) => r.status), ['rejected', 'rejected']);
  assert.equal(aborted, true);
  assert.equal(queuedStarted, false);
  assert.equal(cache.bytes, 0);
});
