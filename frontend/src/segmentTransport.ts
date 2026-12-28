export interface PlaybackSegment {
  index: number;
  start: number;
  duration: number;
  offset: number;
  buffer_duration: number;
  url: string;
  bytes: number;
}
export interface PlaybackTrack { segments: PlaybackSegment[]; }
export interface PlaybackManifest {
  version: 1;
  generation: string;
  segment_seconds: number;
  sample_rate: number;
  duration: number;
  tracks: Record<string, PlaybackTrack>;
}
export interface LoopRange { enabled: boolean; start: number; end: number; }
export interface TransportSnapshot {
  position: number;
  playing: boolean;
  buffering: boolean;
  readyTracks: number;
  totalTracks: number;
  error: string | null;
}
export type SegmentLoader = (track: string, segment: PlaybackSegment, signal: AbortSignal) => Promise<AudioBuffer>;

type CacheEntry = { buffer?: AudioBuffer; promise?: Promise<AudioBuffer>; bytes: number; pins: number; };
type CacheWaiter = { signal: AbortSignal; resolve: () => void; reject: (error: unknown) => void; onAbort: () => void; };
type PlannedPiece = { start: number; end: number; segments: Map<string, PlaybackSegment>; };
type ActiveSource = { track: string; source: AudioBufferSourceNode; gain: GainNode; };
type ScheduledPiece = {
  contextStart: number;
  contextEnd: number;
  mediaStart: number;
  mediaEnd: number;
  sources: ActiveSource[];
  cacheKeys: string[];
};

function abortError(): DOMException { return new DOMException('Audio loading was cancelled', 'AbortError'); }
function audioBufferBytes(buffer: AudioBuffer): number {
  return Math.max(0, buffer.length * buffer.numberOfChannels * Float32Array.BYTES_PER_ELEMENT);
}

/** De-duplicates decoded buffers, limits network/decode concurrency, and LRU-evicts unpinned segments. */
export class AudioBufferCache {
  readonly maxBytes: number;
  readonly maxConcurrent: number;
  private entries = new Map<string, CacheEntry>();
  private controllers = new Set<AbortController>();
  private waiters: CacheWaiter[] = [];
  private slots: number;
  private totalBytes = 0;
  private disposed = false;

  constructor(maxBytes = 64 * 1024 * 1024, maxConcurrent = 4) {
    this.maxBytes = Math.max(1, maxBytes);
    this.maxConcurrent = Math.max(1, maxConcurrent);
    this.slots = this.maxConcurrent;
  }
  get bytes(): number { return this.totalBytes; }
  get cachedCount(): number {
    let count = 0;
    this.entries.forEach((entry) => { if (entry.buffer) count += 1; });
    return count;
  }

  pin(key: string): void {
    if (this.disposed) return;
    let entry = this.entries.get(key);
    if (!entry) {
      entry = { bytes: 0, pins: 0 };
      this.entries.set(key, entry);
    }
    entry.pins += 1;
    this.touch(key, entry);
  }

  unpin(key: string): void {
    const entry = this.entries.get(key);
    if (!entry) return;
    entry.pins = Math.max(0, entry.pins - 1);
    this.evict();
  }

  async getOrLoad(key: string, loader: (signal: AbortSignal) => Promise<AudioBuffer>): Promise<AudioBuffer> {
    if (this.disposed) throw abortError();
    let entry = this.entries.get(key);
    if (entry?.buffer) {
      this.touch(key, entry);
      return entry.buffer;
    }
    if (entry?.promise) {
      this.touch(key, entry);
      return entry.promise;
    }
    if (!entry) {
      entry = { bytes: 0, pins: 0 };
      this.entries.set(key, entry);
    }
    const controller = new AbortController();
    this.controllers.add(controller);
    const activeEntry = entry;
    const promise = (async () => {
      let acquired = false;
      try {
        await this.acquire(controller.signal);
        acquired = true;
        const buffer = await loader(controller.signal);
        if (this.disposed || controller.signal.aborted) throw abortError();
        activeEntry.buffer = buffer;
        activeEntry.bytes = audioBufferBytes(buffer);
        this.totalBytes += activeEntry.bytes;
        this.touch(key, activeEntry);
        this.evict();
        return buffer;
      } finally {
        if (acquired) this.release();
        this.controllers.delete(controller);
      }
    })();
    activeEntry.promise = promise;
    try {
      return await promise;
    } catch (error) {
      if (this.entries.get(key) === activeEntry) {
        this.entries.delete(key);
        this.totalBytes = Math.max(0, this.totalBytes - activeEntry.bytes);
      }
      throw error;
    } finally {
      if (activeEntry.promise === promise) activeEntry.promise = undefined;
      this.evict();
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.controllers.forEach((controller) => controller.abort());
    this.controllers.clear();
    for (const waiter of this.waiters.splice(0)) {
      waiter.signal.removeEventListener('abort', waiter.onAbort);
      waiter.reject(abortError());
    }
    this.entries.clear();
    this.totalBytes = 0;
  }

  private acquire(signal: AbortSignal): Promise<void> {
    if (this.disposed || signal.aborted) return Promise.reject(abortError());
    if (this.slots > 0) {
      this.slots -= 1;
      return Promise.resolve();
    }
    return new Promise((resolve, reject) => {
      const waiter: CacheWaiter = {
        signal, resolve, reject,
        onAbort: () => {
          const index = this.waiters.indexOf(waiter);
          if (index >= 0) this.waiters.splice(index, 1);
          reject(abortError());
        },
      };
      this.waiters.push(waiter);
      signal.addEventListener('abort', waiter.onAbort, { once: true });
    });
  }

  private release(): void {
    while (this.waiters.length > 0) {
      const waiter = this.waiters.shift()!;
      waiter.signal.removeEventListener('abort', waiter.onAbort);
      if (waiter.signal.aborted || this.disposed) {
        waiter.reject(abortError());
        continue;
      }
      waiter.resolve();
      return;
    }
    this.slots = Math.min(this.maxConcurrent, this.slots + 1);
  }

  private touch(key: string, entry: CacheEntry): void {
    if (!this.entries.has(key)) return;
    this.entries.delete(key);
    this.entries.set(key, entry);
  }

  private evict(): void {
    while (this.totalBytes > this.maxBytes) {
      let evicted = false;
      for (const [key, entry] of this.entries) {
        if (!entry.buffer || entry.promise || entry.pins > 0) continue;
        this.entries.delete(key);
        this.totalBytes = Math.max(0, this.totalBytes - entry.bytes);
        evicted = true;
        break;
      }
      if (!evicted) return;
    }
  }
}

/** Schedules aligned segment groups against one AudioContext clock. */
export class SegmentTransport {
  private context: AudioContext;
  private manifest: PlaybackManifest;
  private keyPrefix: string;
  private cache: AudioBufferCache;
  private loader: SegmentLoader;
  private onState: (snapshot: TransportSnapshot) => void;
  private leadSeconds: number;
  private aheadSeconds: number;
  private operation = 0;
  private intent = false;
  private disposed = false;
  private pumping = new Set<number>();
  private pieces: ScheduledPiece[] = [];
  private trackKeys: string[] = [];
  private muted = new Set<string>();
  private solo = new Set<string>();
  private loop: LoopRange = { enabled: false, start: 0, end: 0 };
  private cursorMedia = 0;
  private playbackEnd = 0;
  private cursorContext = 0;
  private lastBoundaryMedia = 0;
  private lastBoundaryContext = 0;
  private readyTracks = 0;
  private totalTracks = 0;
  private waveformOperation = 0;
  private waveformLeaseKeys = new Set<string>();
  private waveformRequests = new Map<number, { keys: Set<string>; ownsPins: boolean }>();
  private error: string | null = null;
  private seekTimer: ReturnType<typeof setTimeout> | null = null;
  private firstResolver: ((scheduled: boolean) => void) | null = null;

  constructor(options: {
    context: AudioContext;
    manifest: PlaybackManifest;
    keyPrefix: string;
    cache: AudioBufferCache;
    loader: SegmentLoader;
    onState: (snapshot: TransportSnapshot) => void;
    leadSeconds?: number;
    aheadSeconds?: number;
  }) {
    this.context = options.context;
    this.manifest = options.manifest;
    this.playbackEnd = options.manifest.duration;
    this.keyPrefix = options.keyPrefix;
    this.cache = options.cache;
    this.loader = options.loader;
    this.onState = options.onState;
    this.leadSeconds = options.leadSeconds ?? 0.06;
    this.aheadSeconds = options.aheadSeconds ?? 8;
  }

  updateManifest(manifest: PlaybackManifest): void {
    if (manifest.generation !== this.manifest.generation) throw new Error('A new transport instance is required when the playback generation changes.');
    this.manifest = manifest;
  }

  play(
    position: number,
    trackKeys: string[],
    loop: LoopRange,
    muted: ReadonlySet<string> = this.muted,
    solo: ReadonlySet<string> = this.solo,
    endAt?: number,
  ): Promise<boolean> {
    if (this.disposed) return Promise.resolve(false);
    this.clearSeekTimer();
    this.operation += 1;
    this.resolveFirst(false);
    this.stopPieces();
    this.intent = true;
    this.trackKeys = [...new Set(trackKeys)];
    this.loop = this.validLoop(endAt == null ? loop : { ...loop, enabled: false });
    this.playbackEnd = endAt == null ? this.manifest.duration : Math.max(0, Math.min(endAt, this.manifest.duration));
    this.muted = new Set(muted);
    this.solo = new Set(solo);
    this.error = null;
    this.readyTracks = 0;
    this.totalTracks = this.trackKeys.length;
    this.cursorMedia = Math.min(this.normalizeStart(position), this.playbackEnd);
    this.lastBoundaryMedia = this.cursorMedia;
    this.lastBoundaryContext = this.context.currentTime;
    this.cursorContext = this.context.currentTime + this.leadSeconds;
    const token = this.operation;
    const promise = new Promise<boolean>((resolve) => { this.firstResolver = resolve; });
    this.emit();
    this.requestPump(token);
    return promise;
  }

  /** Audition once, sample-bounded even when a clip crosses segment boundaries. */
  playRange(start: number, end: number, trackKeys: string[]): Promise<boolean> {
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
      return Promise.reject(new Error('Invalid audition time range.'));
    }
    return this.play(start, trackKeys, { enabled: false, start, end }, new Set(), new Set(), end);
  }

  pause(): number {
    const position = this.positionAt(this.context.currentTime);
    this.operation += 1;
    this.intent = false;
    this.clearSeekTimer();
    this.resolveFirst(false);
    this.stopPieces();
    this.cursorMedia = position;
    this.lastBoundaryMedia = position;
    this.lastBoundaryContext = this.context.currentTime;
    this.cursorContext = 0;
    this.emit();
    return position;
  }

  stop(): void {
    this.pause();
    this.cursorMedia = 0;
    this.lastBoundaryMedia = 0;
    this.emit();
  }

  seek(position: number, debounceMs = 80): Promise<boolean> {
    const bounded = Math.max(0, Math.min(position, this.manifest.duration));
    if (!this.intent) {
      this.cursorMedia = bounded;
      this.lastBoundaryMedia = bounded;
      this.emit();
      return Promise.resolve(true);
    }
    this.operation += 1;
    const token = this.operation;
    this.clearSeekTimer();
    this.resolveFirst(false);
    this.stopPieces();
    this.cursorMedia = this.normalizeStart(bounded);
    this.lastBoundaryMedia = this.cursorMedia;
    this.lastBoundaryContext = this.context.currentTime;
    this.cursorContext = 0;
    this.readyTracks = 0;
    this.totalTracks = this.trackKeys.length;
    const promise = new Promise<boolean>((resolve) => { this.firstResolver = resolve; });
    this.emit();
    this.seekTimer = setTimeout(() => {
      this.seekTimer = null;
      if (!this.isCurrent(token) || !this.intent) return;
      this.cursorContext = this.context.currentTime + this.leadSeconds;
      this.requestPump(token);
    }, Math.max(0, debounceMs));
    return promise;
  }

  setTrackKeys(trackKeys: string[]): void {
    const next = [...new Set(trackKeys)];
    if (next.length === this.trackKeys.length && next.every((key, index) => key === this.trackKeys[index])) return;
    const position = this.positionAt(this.context.currentTime);
    if (this.intent) void this.play(position, next, this.loop, this.muted, this.solo);
    else {
      this.trackKeys = next;
      this.totalTracks = next.length;
      this.readyTracks = 0;
      this.emit();
    }
  }

  setLoop(loop: LoopRange): void {
    const next = this.validLoop(loop);
    if (next.enabled === this.loop.enabled && next.start === this.loop.start && next.end === this.loop.end) return;
    const position = this.positionAt(this.context.currentTime);
    if (this.intent) void this.play(position, this.trackKeys, next, this.muted, this.solo);
    else {
      this.loop = next;
      this.cursorMedia = this.normalizeStart(position);
      this.lastBoundaryMedia = this.cursorMedia;
      this.emit();
    }
  }

  setGains(muted: ReadonlySet<string>, solo: ReadonlySet<string>): void {
    this.muted = new Set(muted);
    this.solo = new Set(solo);
    const now = this.context.currentTime;
    for (const piece of this.pieces) {
      for (const active of piece.sources) active.gain.gain.setTargetAtTime(this.gainFor(active.track), now, 0.012);
    }
  }

  clearError(): void {
    this.error = null;
    this.emit();
  }

  tick(): TransportSnapshot {
    if (this.disposed) return this.snapshot();
    const now = this.context.currentTime;
    this.prune(now);
    if (this.intent && this.error && this.pieces.length === 0) {
      this.intent = false;
      this.resolveFirst(false);
    } else if (this.intent && !this.loop.enabled && this.cursorMedia >= this.playbackEnd - 1e-5
      && this.pieces.length === 0 && now >= this.lastBoundaryContext) {
      this.intent = false;
      this.cursorMedia = this.playbackEnd;
      this.lastBoundaryMedia = this.playbackEnd;
      this.resolveFirst(true);
    }
    if (this.intent && this.needsPump(now)) this.requestPump(this.operation);
    const snapshot = this.snapshot();
    this.onState(snapshot);
    return snapshot;
  }

  getSnapshot(): TransportSnapshot {
    return this.snapshot();
  }

  /** Samples a bounded waveform window through this transport's existing segment loader and cache. */
  async getWaveform(
    track: string,
    range: { start: number; end: number },
    bins = 64,
    manifest: PlaybackManifest = this.manifest,
    keyPrefix = this.keyPrefix,
  ): Promise<number[]> {
    if (!Number.isFinite(range.start) || !Number.isFinite(range.end)) {
      throw new Error('Invalid waveform time range.');
    }
    const start = Math.max(0, Math.min(range.start, manifest.duration));
    const end = Math.max(0, Math.min(range.end, manifest.duration));
    if (end - start <= 1e-5) throw new Error('Invalid waveform time range.');
    const binCount = Number.isFinite(bins) ? Math.min(512, Math.max(1, Math.floor(bins))) : 64;
    const segments = manifest.tracks[track]?.segments;
    if (!segments?.length) throw new Error('The playlist is missing track segments: ' + track);
    if (this.disposed) throw abortError();

    const token = ++this.waveformOperation;
    this.releasePendingWaveformPins();
    const waveform = new Float32Array(binCount);
    const overlapping = segments.filter((segment) => segment.start < end
      && segment.start + segment.duration > start);
    if (overlapping.length === 0) throw new Error('The playlist is missing a segment in the requested waveform range.');

    const nextLeaseKeys = new Set(overlapping.map((segment) => keyPrefix + ':' + track + ':' + segment.index));
    const requestPins = { keys: new Set<string>(), ownsPins: true };
    for (const key of nextLeaseKeys) {
      if (this.waveformLeaseKeys.has(key)) continue;
      this.cache.pin(key);
      requestPins.keys.add(key);
    }
    this.waveformRequests.set(token, requestPins);

    try {
      for (const segment of overlapping) {
        if (this.disposed || token !== this.waveformOperation) throw abortError();
        const clipStart = Math.max(start, segment.start);
        const clipEnd = Math.min(end, segment.start + segment.duration, manifest.duration);
        if (clipEnd <= clipStart) continue;
        const key = keyPrefix + ':' + track + ':' + segment.index;
        const buffer = await this.cache.getOrLoad(key, (signal) => this.loader(track, segment, signal));
        if (this.disposed || token !== this.waveformOperation) throw abortError();
        const sampleRate = buffer.sampleRate;
        const offsetStart = segment.offset + (clipStart - segment.start);
        const offsetEnd = segment.offset + (clipEnd - segment.start);
        const tolerance = Math.max(0.001, 2 / Math.max(1, sampleRate));
        if (!(sampleRate > 0) || offsetStart < -tolerance || offsetEnd > buffer.duration + tolerance) {
          throw new Error('Track segment offset exceeds the decoded range: ' + track);
        }
        const firstFrame = Math.max(0, Math.floor(offsetStart * sampleRate));
        const endFrame = Math.min(buffer.length, Math.ceil(offsetEnd * sampleRate));
        const channels = Array.from({ length: buffer.numberOfChannels }, (_, channel) => buffer.getChannelData(channel));
        for (let frame = firstFrame; frame < endFrame; frame += 1) {
          const mediaTime = segment.start + frame / sampleRate - segment.offset;
          if (mediaTime < clipStart - 1e-9 || mediaTime >= clipEnd) continue;
          const binPosition = ((mediaTime - start) / (end - start)) * binCount;
          const bin = Math.min(binCount - 1, Math.max(0, Math.floor(binPosition + 1e-9)));
          let amplitude = 0;
          for (const channel of channels) {
            amplitude = Math.max(amplitude, Math.abs(channel[frame] ?? 0));
          }
          waveform[bin] = Math.max(waveform[bin], Math.min(1, amplitude));
        }
      }

      if (this.disposed || token !== this.waveformOperation) throw abortError();
      const previousLeaseKeys = this.waveformLeaseKeys;
      this.waveformLeaseKeys = nextLeaseKeys;
      this.waveformRequests.delete(token);
      requestPins.ownsPins = false;
      for (const key of previousLeaseKeys) {
        if (!nextLeaseKeys.has(key)) this.cache.unpin(key);
      }
      return Array.from(waveform);
    } catch (error) {
      if (this.waveformRequests.get(token) === requestPins) this.waveformRequests.delete(token);
      if (requestPins.ownsPins) {
        for (const key of requestPins.keys) this.cache.unpin(key);
        requestPins.ownsPins = false;
      }
      throw error;
    }
  }

  /** Releases the current waveform window and cancels any in-flight waveform reads. */
  clearWaveform(): void {
    this.waveformOperation += 1;
    this.releasePendingWaveformPins();
    for (const key of this.waveformLeaseKeys) this.cache.unpin(key);
    this.waveformLeaseKeys.clear();
  }

  private releasePendingWaveformPins(): void {
    for (const request of this.waveformRequests.values()) {
      if (!request.ownsPins) continue;
      for (const key of request.keys) this.cache.unpin(key);
      request.ownsPins = false;
    }
    this.waveformRequests.clear();
  }

  private snapshot(): TransportSnapshot {
    const now = this.context.currentTime;
    return {
      position: this.positionAt(now),
      playing: this.intent,
      buffering: this.intent && !this.error && !this.pieces.some((piece) => piece.contextEnd > now),
      readyTracks: this.readyTracks,
      totalTracks: this.totalTracks,
      error: this.error,
    };
  }

  getPosition(): number { return this.positionAt(this.context.currentTime); }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.operation += 1;
    this.clearWaveform();
    this.intent = false;
    this.clearSeekTimer();
    this.resolveFirst(false);
    this.stopPieces();
  }

  private validLoop(loop: LoopRange): LoopRange {
    const start = Math.max(0, Math.min(loop.start, this.manifest.duration));
    const end = Math.max(0, Math.min(loop.end, this.manifest.duration));
    return { enabled: loop.enabled && end - start > 1e-4, start, end };
  }

  private normalizeStart(position: number): number {
    let bounded = Math.max(0, Math.min(position, this.manifest.duration));
    if (this.loop.enabled && this.loop.end > this.loop.start && bounded >= this.loop.end) {
      bounded = this.loop.start + ((bounded - this.loop.end) % (this.loop.end - this.loop.start));
    }
    return bounded;
  }

  private isCurrent(token: number): boolean {
    return !this.disposed && this.intent && token === this.operation;
  }

  private needsPump(now: number): boolean {
    if (!this.trackKeys.length || this.seekTimer || this.error) return false;
    if (!this.loop.enabled && this.cursorMedia >= this.playbackEnd - 1e-5) return false;
    return this.cursorContext < now + this.aheadSeconds;
  }

  private requestPump(token: number): void {
    if (!this.isCurrent(token) || this.seekTimer || this.pumping.has(token) || !this.needsPump(this.context.currentTime)) return;
    this.pumping.add(token);
    void this.runPump(token).catch((error) => this.fail(token, error)).finally(() => {
      this.pumping.delete(token);
      if (this.intent && !this.disposed && !this.seekTimer && token !== this.operation
        && this.needsPump(this.context.currentTime)) this.requestPump(this.operation);
    });
  }

  private async runPump(token: number): Promise<void> {
    if (!this.trackKeys.length) {
      this.fail(token, new Error('No playable tracks are available.'));
      return;
    }
    let iterations = 0;
    while (this.isCurrent(token) && this.cursorContext < this.context.currentTime + this.aheadSeconds && iterations < 32) {
      const plan = this.planNext();
      if (!plan) {
        this.cursorMedia = this.playbackEnd;
        this.emit();
        return;
      }
      const duration = plan.end - plan.start;
      if (!(duration > 1e-5)) throw new Error('Segment duration is invalid; playback cannot continue.');
      const keys = this.trackKeys.map((track) => this.cacheKey(track, plan.segments.get(track)!));
      keys.forEach((key) => this.cache.pin(key));
      this.readyTracks = 0;
      this.totalTracks = this.trackKeys.length;
      this.emit();
      const loaded = new Map<string, AudioBuffer>();
      try {
        await Promise.all(this.trackKeys.map(async (track, index) => {
          const segment = plan.segments.get(track)!;
          const buffer = await this.cache.getOrLoad(keys[index], (signal) => this.loader(track, segment, signal));
          loaded.set(track, buffer);
          if (this.isCurrent(token)) {
            this.readyTracks += 1;
            this.emit();
          }
        }));
      } catch (error) {
        keys.forEach((key) => this.cache.unpin(key));
        if (this.isCurrent(token)) this.fail(token, error);
        return;
      }
      if (!this.isCurrent(token)) {
        keys.forEach((key) => this.cache.unpin(key));
        return;
      }
      try {
        this.validateBuffers(plan, loaded, duration);
        const now = this.context.currentTime;
        const when = this.cursorContext > now + 0.002 ? this.cursorContext : now + this.leadSeconds;
        const piece = this.startPiece(plan, loaded, keys, when, duration);
        this.pieces.push(piece);
        this.cursorMedia = plan.end;
        this.cursorContext = when + duration;
        this.resolveFirst(true);
        this.emit();
      } catch (error) {
        keys.forEach((key) => this.cache.unpin(key));
        if (this.isCurrent(token)) this.fail(token, error);
        return;
      }
      iterations += 1;
    }
  }

  private planNext(): PlannedPiece | null {
    if (this.loop.enabled && this.cursorMedia >= this.loop.end - 1e-5) this.cursorMedia = this.loop.start;
    if (!this.loop.enabled && this.cursorMedia >= this.playbackEnd - 1e-5) return null;
    const position = this.cursorMedia;
    const firstTrack = this.trackKeys[0];
    const firstSegments = this.manifest.tracks[firstTrack]?.segments;
    if (!firstSegments?.length) throw new Error('The playlist is missing track segments: ' + firstTrack);
    const reference = this.findSegment(firstSegments, position);
    if (!reference) throw new Error('The playlist is missing the segment at time ' + position.toFixed(3) + ' for track: ' + firstTrack);
    const segments = new Map<string, PlaybackSegment>([[firstTrack, reference]]);
    let end = Math.min(reference.start + reference.duration, this.playbackEnd);
    if (this.loop.enabled) end = Math.min(end, this.loop.end);
    for (const track of this.trackKeys.slice(1)) {
      const trackSegments = this.manifest.tracks[track]?.segments;
      if (!trackSegments?.length) throw new Error('The playlist is missing track segments: ' + track);
      const segment = trackSegments.find((candidate) => candidate.index === reference.index);
      if (!segment) throw new Error('Track segment index mismatch: ' + track);
      if (Math.abs(segment.start - reference.start) > 0.002 || Math.abs(segment.duration - reference.duration) > 0.002) {
        throw new Error('Stem segments are not aligned: ' + track);
      }
      segments.set(track, segment);
    }
    if (end <= position + 1e-5) throw new Error('Playback segment boundary is invalid.');
    return { start: position, end, segments };
  }

  private findSegment(segments: PlaybackSegment[], position: number): PlaybackSegment | null {
    return segments.find((segment) => position >= segment.start - 1e-5
      && position < segment.start + segment.duration - 1e-6) ?? null;
  }

  private validateBuffers(plan: PlannedPiece, buffers: Map<string, AudioBuffer>, duration: number): void {
    const tolerance = Math.max(0.001, 2 / Math.max(1, this.context.sampleRate));
    for (const track of this.trackKeys) {
      const segment = plan.segments.get(track)!;
      const buffer = buffers.get(track);
      if (!buffer) throw new Error('Track segment has not loaded: ' + track);
      const expectedBufferDuration = segment.buffer_duration ?? 0;
      if (expectedBufferDuration > 0 && Math.abs(buffer.duration - expectedBufferDuration) > tolerance) {
        throw new Error('Decoded track segment length is invalid: ' + track);
      }
      const offset = Math.max(0, segment.offset + (plan.start - segment.start));
      if (offset + duration > buffer.duration + tolerance) {
        throw new Error('Track segment offset exceeds the decoded range: ' + track);
      }
    }
  }

  private startPiece(
    plan: PlannedPiece,
    buffers: Map<string, AudioBuffer>,
    cacheKeys: string[],
    when: number,
    duration: number,
  ): ScheduledPiece {
    const sources: ActiveSource[] = [];
    try {
      this.trackKeys.forEach((track) => {
        const segment = plan.segments.get(track)!;
        const source = this.context.createBufferSource();
        const gain = this.context.createGain();
        source.buffer = buffers.get(track)!;
        source.connect(gain);
        gain.connect(this.context.destination);
        gain.gain.value = this.gainFor(track);
        sources.push({ track, source, gain });
        const offset = Math.max(0, segment.offset + (plan.start - segment.start));
        source.start(when, offset, duration);
        source.onended = () => { if (!this.disposed) this.tick(); };
      });
    } catch (error) {
      sources.forEach(({ source, gain }) => {
        source.onended = null;
        try { source.stop(); } catch {}
        source.disconnect();
        gain.disconnect();
      });
      throw error;
    }
    return { contextStart: when, contextEnd: when + duration, mediaStart: plan.start, mediaEnd: plan.end, sources, cacheKeys };
  }

  private gainFor(track: string): number {
    if (track === 'original') return 0.92;
    const hasSolo = this.solo.size > 0;
    return !this.muted.has(track) && (!hasSolo || this.solo.has(track)) ? 1 : 0;
  }

  private cacheKey(track: string, segment: PlaybackSegment): string {
    return this.keyPrefix + ':' + track + ':' + segment.index;
  }

  private positionAt(now: number): number {
    this.prune(now);
    for (let index = this.pieces.length - 1; index >= 0; index -= 1) {
      const piece = this.pieces[index];
      if (piece.contextStart <= now && now < piece.contextEnd) {
        return Math.max(0, Math.min(this.manifest.duration, piece.mediaStart + (now - piece.contextStart)));
      }
    }
    return Math.max(0, Math.min(this.manifest.duration, this.lastBoundaryMedia));
  }

  private prune(now: number): void {
    for (let index = 0; index < this.pieces.length;) {
      const piece = this.pieces[index];
      if (piece.contextEnd > now) {
        index += 1;
        continue;
      }
      if (piece.contextEnd >= this.lastBoundaryContext) {
        this.lastBoundaryMedia = piece.mediaEnd;
        this.lastBoundaryContext = piece.contextEnd;
      }
      this.releasePiece(piece);
      this.pieces.splice(index, 1);
    }
  }

  private releasePiece(piece: ScheduledPiece): void {
    piece.sources.forEach(({ source, gain }) => {
      source.onended = null;
      source.disconnect();
      gain.disconnect();
    });
    piece.cacheKeys.forEach((key) => this.cache.unpin(key));
  }

  private stopPieces(): void {
    for (const piece of this.pieces) {
      piece.sources.forEach(({ source, gain }) => {
        source.onended = null;
        try { source.stop(); } catch {}
        source.disconnect();
        gain.disconnect();
      });
      piece.cacheKeys.forEach((key) => this.cache.unpin(key));
    }
    this.pieces = [];
  }

  private fail(token: number, error: unknown): void {
    if (!this.isCurrent(token)) return;
    this.error = error instanceof Error ? error.message : 'Failed to load audio segments.';
    this.resolveFirst(false);
    if (this.pieces.length === 0) this.intent = false;
    this.emit();
  }

  private emit(): void {
    if (!this.disposed) this.onState(this.snapshot());
  }

  private resolveFirst(scheduled: boolean): void {
    const resolver = this.firstResolver;
    this.firstResolver = null;
    resolver?.(scheduled);
  }

  private clearSeekTimer(): void {
    if (this.seekTimer == null) return;
    clearTimeout(this.seekTimer);
    this.seekTimer = null;
  }
}
