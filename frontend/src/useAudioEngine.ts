import { useCallback, useEffect, useRef, useState } from 'react';
import { withBasePath } from './types';
import type { AnalysisResult, EventItem, Instrument, PlaybackManifest as ApiPlaybackManifest, Track } from './types';
import { buildDrumPreviewManifest, previewTrackKey, previewVoice, renderDrumPreview } from './drumPreview';
import type { PreviewVoice } from './drumPreview';
import { classifyDrumEvent } from './timelineHelpers';
import { auditionWindow } from './audition';
import { AudioBufferCache, SegmentTransport } from './segmentTransport';
import type { LoopRange, PlaybackManifest as TransportManifest, SegmentLoader, TransportSnapshot } from './segmentTransport';

export type PlaybackMode = 'stems' | 'original' | 'drum_preview';

type EngineOptions = {
  jobId: string | null;
  result: AnalysisResult | null;
};

type BufferProgress = {
  ready: number;
  total: number;
};

export type SwipeAudioSource = 'original' | 'drums';
export type SwipeAudioRange = { start: number; end: number };
type SwipeReviewState = { range: SwipeAudioRange; source: SwipeAudioSource };

function trackAudioUrl(jobId: string, track: Track | null): string {
  if (track?.audio_url) return withBasePath(track.audio_url);
  const stem = track?.instrument ?? 'original';
  return withBasePath('/api/jobs/' + encodeURIComponent(jobId) + '/audio/' + stem);
}

function tracksForMode(result: AnalysisResult, mode: PlaybackMode): string[] {
  if (mode === 'original') return ['original'];
  if (mode === 'drum_preview') {
    const voices = result.events.filter((event) => event.instrument === 'drums' && event.review_status !== 'rejected')
      .map((event) => previewTrackKey(classifyDrumEvent(event.event_type)));
    return [...new Set(voices)];
  }
  return result.tracks.filter((track) => track.available).map((track) => track.instrument);
}

function makeLegacyManifest(jobId: string, result: AnalysisResult): TransportManifest {
  const duration = Math.max(0, result.duration);
  const tracks: Record<string, TransportManifest['tracks'][string]> = {};
  const addTrack = (key: string, url: string) => {
    tracks[key] = {
      segments: [{
        index: 0,
        start: 0,
        duration,
        offset: 0,
        buffer_duration: 0,
        url,
        bytes: 0,
      }],
    };
  };
  addTrack('original', trackAudioUrl(jobId, null));
  for (const track of result.tracks) {
    if (track.available) addTrack(track.instrument, trackAudioUrl(jobId, track));
  }
  return {
    version: 1,
    generation: 'legacy-full-track',
    segment_seconds: Math.max(0.1, duration),
    sample_rate: result.sample_rate || 44100,
    duration,
    tracks,
  };
}

function manifestFor(
  jobId: string,
  result: AnalysisResult,
  trackKeys: string[],
): { manifest: TransportManifest; generation: string } {
  if (trackKeys.length && trackKeys.every((key) => previewVoice(key) != null)) {
    const manifest = buildDrumPreviewManifest(result);
    return { manifest, generation: manifest.generation };
  }
  const playback = result.playback as ApiPlaybackManifest | null | undefined;
  if (playback && trackKeys.every((key) => playback.tracks[key]?.segments?.length)) {
    return { manifest: playback as unknown as TransportManifest, generation: playback.generation };
  }
  const legacy = makeLegacyManifest(jobId, result);
  return { manifest: legacy, generation: legacy.generation };
}

function abortError(): DOMException {
  return new DOMException('Audio loading was cancelled', 'AbortError');
}

function abortableDelay(milliseconds: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(abortError());
      return;
    }
    const timer = window.setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, milliseconds);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(abortError());
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

export function useAudioEngine({ jobId, result }: EngineOptions) {
  const [position, setPositionState] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [buffering, setBuffering] = useState(false);
  const [bufferProgress, setBufferProgress] = useState<BufferProgress>({ ready: 0, total: 0 });
  const [error, setError] = useState<string | null>(null);
  const [auditioningEventId, setAuditioningEventId] = useState<string | null>(null);
  const [auditionSource, setAuditionSource] = useState<Instrument | 'original' | 'drum_preview' | null>(null);
  const auditionRef = useRef<string | null>(null);
  const swipeReviewRef = useRef<SwipeReviewState | null>(null);
  const swipePreviousLoopRef = useRef<LoopRange | null>(null);
  const swipeWaveformRequestRef = useRef(0);
  const [mode, setMode] = useState<PlaybackMode>('stems');
  const [muted, setMuted] = useState<Set<Instrument>>(() => new Set());
  const [solo, setSolo] = useState<Set<Instrument>>(() => new Set());
  const [drumMuted, setDrumMuted] = useState<Set<PreviewVoice>>(() => new Set());
  const [drumSolo, setDrumSolo] = useState<Set<PreviewVoice>>(() => new Set());
  const drumMutedRef = useRef(drumMuted);
  const drumSoloRef = useRef(drumSolo);
  const [loopEnabled, setLoopEnabled] = useState(false);
  const [loopStart, setLoopStart] = useState(0);
  const [loopEnd, setLoopEnd] = useState(result?.duration ?? 0);

  const contextRef = useRef<AudioContext | null>(null);
  const cacheRef = useRef<AudioBufferCache | null>(null);
  const cacheJobIdRef = useRef<string | null>(null);
  const transportRef = useRef<SegmentTransport | null>(null);
  const transportKeyRef = useRef<string | null>(null);
  const operationRef = useRef(0);
  const wantsPlaybackRef = useRef(false);
  const positionRef = useRef(0);
  const durationRef = useRef(result?.duration ?? 0);
  const loopRef = useRef<LoopRange>({ enabled: loopEnabled, start: loopStart, end: loopEnd });
  const mutedRef = useRef(muted);
  const soloRef = useRef(solo);
  const modeRef = useRef(mode);

  durationRef.current = result?.duration ?? 0;
  loopRef.current = { enabled: loopEnabled, start: loopStart, end: loopEnd };
  mutedRef.current = muted;
  soloRef.current = solo;
  modeRef.current = mode;
  drumMutedRef.current = drumMuted;
  drumSoloRef.current = drumSolo;

  const playbackGains = useCallback(() => {
    if (modeRef.current === 'drum_preview') {
      return {
        muted: new Set([...drumMutedRef.current].map(previewTrackKey)),
        solo: new Set([...drumSoloRef.current].map(previewTrackKey)),
      };
    }
    return { muted: mutedRef.current, solo: soloRef.current };
  }, []);

  const updatePosition = useCallback((next: number) => {
    positionRef.current = next;
    setPositionState(next);
  }, []);

  const clearAudition = useCallback(() => {
    auditionRef.current = null;
    setAuditioningEventId(null);
    setAuditionSource(null);
  }, []);

  const applySnapshot = useCallback((snapshot: TransportSnapshot) => {
    positionRef.current = snapshot.position;
    setPositionState(snapshot.position);
    wantsPlaybackRef.current = snapshot.playing;
    setPlaying(snapshot.playing);
    setBuffering(snapshot.buffering);
    setBufferProgress({ ready: snapshot.readyTracks, total: snapshot.totalTracks });
    setError(snapshot.error);
    if (!snapshot.playing && !swipeReviewRef.current) clearAudition();
  }, [clearAudition]);

  const getContext = useCallback(() => {
    if (!contextRef.current) {
      const AudioContextConstructor = window.AudioContext;
      if (!AudioContextConstructor) throw new Error('This browser does not support Web Audio; audio playback is unavailable.');
      contextRef.current = new AudioContextConstructor();
    }
    return contextRef.current;
  }, []);

  const ensureTransport = useCallback((requestedMode: PlaybackMode) => {
    if (!jobId || !result) return null;
    const trackKeys = tracksForMode(result, requestedMode);
    if (trackKeys.length === 0) throw new Error('No playable stem audio is available.');
    const selected = manifestFor(jobId, result, trackKeys);
    const key = jobId + ':' + selected.generation;
    const context = getContext();

    if (!cacheRef.current || cacheJobIdRef.current !== jobId) {
      transportRef.current?.dispose();
      cacheRef.current?.dispose();
      cacheRef.current = new AudioBufferCache(64 * 1024 * 1024, 4);
      cacheJobIdRef.current = jobId;
      transportRef.current = null;
      transportKeyRef.current = null;
    }

    if (!transportRef.current || transportKeyRef.current !== key) {
      transportRef.current?.dispose();
      const loader: SegmentLoader = async (track, segment, signal) => {
        const voice = previewVoice(track);
        if (voice) {
          if (signal.aborted) throw abortError();
          const sampleRate = selected.manifest.sample_rate;
          const frames = Math.max(1, Math.round(segment.duration * sampleRate));
          const samples = renderDrumPreview(result.events, voice, segment.start, frames, sampleRate);
          const buffer = context.createBuffer(1, frames, sampleRate);
          buffer.getChannelData(0).set(samples);
          return buffer;
        }
        let attempt = 0;
        while (true) {
          const response = await fetch(withBasePath(segment.url), { signal });
          if ((response.status === 429 || response.status === 503) && attempt < 2) {
            attempt += 1;
            await abortableDelay(attempt * 250, signal);
            continue;
          }
          if (!response.ok) {
            throw new Error('Audio segment request failed (HTTP ' + response.status + '): ' + response.statusText);
          }
          const encoded = await response.arrayBuffer();
          return context.decodeAudioData(encoded);
        }
      };
      transportRef.current = new SegmentTransport({
        context,
        manifest: selected.manifest,
        keyPrefix: key,
        cache: cacheRef.current,
        loader,
        onState: applySnapshot,
      });
      transportKeyRef.current = key;
    } else {
      transportRef.current.updateManifest(selected.manifest);
    }
    return transportRef.current;
  }, [applySnapshot, getContext, jobId, result]);

  const prepareSwipePlayback = useCallback(() => {
    let context: AudioContext;
    try {
      context = getContext();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not prepare review audio.');
      return;
    }
    const operation = operationRef.current;
    void context.resume().catch((caught) => {
      if (contextRef.current !== context || operation !== operationRef.current) return;
      setError(caught instanceof Error ? caught.message : 'Could not start the audio device.');
    });
  }, [getContext]);

  const playSwipeLoop = useCallback((range: SwipeAudioRange, source: SwipeAudioSource) => {
    if (!jobId || !result) return;
    const operation = ++operationRef.current;
    transportRef.current?.pause();
    wantsPlaybackRef.current = false;
    if (source === 'drums' && !result.tracks.some((track) => track.instrument === 'drums' && track.available)) {
      setError('The recorded drums stem is not available for this recording.');
      return;
    }
    if (!Number.isFinite(range.start) || !Number.isFinite(range.end)) {
      setError('Invalid review loop time range.');
      return;
    }
    const duration = Math.max(0, durationRef.current);
    const bounded = {
      start: Math.max(0, Math.min(range.start, duration)),
      end: Math.max(0, Math.min(range.end, duration)),
    };
    if (bounded.end - bounded.start <= 1e-4) {
      setError('Invalid review loop time range.');
      return;
    }

    if (!swipeReviewRef.current) swipePreviousLoopRef.current = { ...loopRef.current };
    swipeReviewRef.current = { range: bounded, source };
    auditionRef.current = null;
    setAuditioningEventId(null);
    setAuditionSource(source === 'original' ? 'original' : 'drums');
    const reviewLoop = { enabled: true, ...bounded };
    loopRef.current = reviewLoop;
    setLoopEnabled(true);
    setLoopStart(bounded.start);
    setLoopEnd(bounded.end);

    let transport: SegmentTransport;
    try {
      const selected = ensureTransport(source === 'original' ? 'original' : 'stems');
      if (!selected) throw new Error('No audio is available for review.');
      transport = selected;
    } catch (caught) {
      wantsPlaybackRef.current = false;
      setPlaying(false);
      setBuffering(false);
      setError(caught instanceof Error ? caught.message : 'Could not initialize review audio.');
      return;
    }
    const context = contextRef.current;
    if (!context) return;
    wantsPlaybackRef.current = true;
    updatePosition(bounded.start);
    setError(null);
    setBuffering(true);
    setBufferProgress({ ready: 0, total: 1 });
    transport.clearError();
    const fail = (caught: unknown) => {
      if (operation !== operationRef.current || !wantsPlaybackRef.current) return;
      transport.pause();
      wantsPlaybackRef.current = false;
      setPlaying(false);
      setBuffering(false);
      setError(caught instanceof Error ? caught.message : 'Could not start review audio.');
    };
    void context.resume().catch(fail);
    void transport.play(
      bounded.start,
      [source],
      reviewLoop,
      new Set(),
      new Set(),
    ).catch(fail);
  }, [ensureTransport, jobId, result, updatePosition]);

  const startAt = useCallback((offset: number) => {
    const swipe = swipeReviewRef.current;
    if (swipe) {
      playSwipeLoop(swipe.range, swipe.source);
      return;
    }
    clearAudition();
    if (!jobId || !result) return;
    let transport: SegmentTransport;
    try {
      const selected = ensureTransport(modeRef.current);
      if (!selected) throw new Error('No playable audio is available.');
      transport = selected;
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not initialize audio playback.');
      return;
    }
    const context = contextRef.current;
    if (!context) return;
    const keys = tracksForMode(result, modeRef.current);
    const bounded = Math.max(0, Math.min(offset, Math.max(0, durationRef.current - 0.001)));
    const operation = ++operationRef.current;
    wantsPlaybackRef.current = true;
    updatePosition(bounded);
    setError(null);
    setBuffering(true);
    setBufferProgress({ ready: 0, total: keys.length });
    transport.clearError();
    void context.resume().catch((caught) => {
      if (operation !== operationRef.current || !wantsPlaybackRef.current) return;
      transport.pause();
      wantsPlaybackRef.current = false;
      setPlaying(false);
      setBuffering(false);
      setError(caught instanceof Error ? caught.message : 'Could not start the audio device.');
    });
    const gains = playbackGains();
    void transport.play(bounded, keys, loopRef.current, gains.muted, gains.solo);
  }, [clearAudition, ensureTransport, jobId, playbackGains, playSwipeLoop, result, updatePosition]);

  const stopSwipeReview = useCallback(() => {
    const wasReviewing = swipeReviewRef.current !== null;
    swipeWaveformRequestRef.current += 1;
    transportRef.current?.clearWaveform();
    if (!wasReviewing) return;
    operationRef.current += 1;
    const position = transportRef.current?.pause() ?? positionRef.current;
    wantsPlaybackRef.current = false;
    updatePosition(position);
    setPlaying(false);
    setBuffering(false);
    swipeReviewRef.current = null;
    clearAudition();

    const restoredLoop = swipePreviousLoopRef.current ?? {
      enabled: false,
      start: 0,
      end: durationRef.current,
    };
    swipePreviousLoopRef.current = null;
    loopRef.current = { ...restoredLoop };
    setLoopEnabled(restoredLoop.enabled);
    setLoopStart(restoredLoop.start);
    setLoopEnd(restoredLoop.end);
    setError(null);

    if (!jobId || !result) return;
    try {
      const restored = ensureTransport(modeRef.current);
      if (!restored) return;
      restored.setTrackKeys(tracksForMode(result, modeRef.current));
      restored.setLoop(restoredLoop);
      const gains = playbackGains();
      restored.setGains(gains.muted, gains.solo);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not restore ordinary playback.');
    }
  }, [clearAudition, ensureTransport, jobId, playbackGains, result, updatePosition]);

  const auditionEvent = useCallback((event: EventItem) => {
    if (!jobId || !result) return;
    const hasStem = result.tracks.some((track) => track.instrument === event.instrument && track.available);
    const synthesized = modeRef.current === 'drum_preview' && event.instrument === 'drums';
    const source: Instrument | 'original' | 'drum_preview' = synthesized ? 'drum_preview' : hasStem ? event.instrument : 'original';
    const track = synthesized ? previewTrackKey(classifyDrumEvent(event.event_type)) : hasStem ? event.instrument : 'original';
    let transport: SegmentTransport;
    let range: { start: number; end: number };
    try {
      range = auditionWindow(event, result.duration);
      const selected = ensureTransport(synthesized ? 'drum_preview' : hasStem ? 'stems' : 'original');
      if (!selected) throw new Error('No audio is available for audition.');
      transport = selected;
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not initialize clip audition.');
      return;
    }
    const context = contextRef.current;
    if (!context) return;
    const operation = ++operationRef.current;
    transport.pause();
    transport.clearError();
    auditionRef.current = event.id;
    setAuditioningEventId(event.id);
    setAuditionSource(source);
    wantsPlaybackRef.current = true;
    updatePosition(range.start);
    setError(null);
    setBuffering(true);
    setBufferProgress({ ready: 0, total: 1 });
    const fail = (caught: unknown) => {
      if (operation !== operationRef.current) return;
      transport.pause();
      setError(caught instanceof Error ? caught.message : 'Could not audition the audio clip.');
    };
    void context.resume().catch(fail);
    void transport.playRange(range.start, range.end, [track]).catch(fail);
  }, [ensureTransport, jobId, result, updatePosition]);

  const pause = useCallback(() => {
    if (!swipeReviewRef.current) clearAudition();
    operationRef.current += 1;
    const next = transportRef.current?.pause() ?? positionRef.current;
    wantsPlaybackRef.current = false;
    updatePosition(next);
    setPlaying(false);
    setBuffering(false);
  }, [clearAudition, updatePosition]);

  const stop = useCallback(() => {
    if (swipeReviewRef.current) {
      stopSwipeReview();
      return;
    }
    clearAudition();
    operationRef.current += 1;
    wantsPlaybackRef.current = false;
    transportRef.current?.stop();
    updatePosition(0);
    setPlaying(false);
    setBuffering(false);
    setError(null);
  }, [clearAudition, stopSwipeReview, updatePosition]);

  const togglePlayback = useCallback(() => {
    if (wantsPlaybackRef.current || playing || buffering) pause();
    else startAt(positionRef.current);
  }, [buffering, pause, playing, startAt]);

  const seek = useCallback((nextPosition: number) => {
    if (auditionRef.current) pause();
    const bounded = Math.max(0, Math.min(nextPosition, durationRef.current));
    updatePosition(bounded);
    const transport = transportRef.current;
    if (transport) void transport.seek(bounded, 80);
  }, [pause, updatePosition]);

  const changeMode = useCallback((nextMode: PlaybackMode) => {
    if (swipeReviewRef.current) {
      if (nextMode === modeRef.current) return;
      modeRef.current = nextMode;
      setMode(nextMode);
      return;
    }
    if (auditionRef.current) pause();
    if (nextMode === modeRef.current) return;
    const previousTransport = transportRef.current;
    const current = previousTransport?.getPosition() ?? positionRef.current;
    const wasPlaying = wantsPlaybackRef.current;
    if (modeRef.current === 'drum_preview') {
      drumMutedRef.current = new Set();
      drumSoloRef.current = new Set();
      setDrumMuted(drumMutedRef.current);
      setDrumSolo(drumSoloRef.current);
    }
    modeRef.current = nextMode;
    setMode(nextMode);
    if (!jobId || !result) return;
    try {
      const nextTransport = ensureTransport(nextMode);
      if (!nextTransport) return;
      const keys = tracksForMode(result, nextMode);
      if (wasPlaying && previousTransport === nextTransport) {
        nextTransport.setTrackKeys(keys);
      } else if (wasPlaying) {
        startAt(current);
      } else {
        nextTransport.setTrackKeys(keys);
        const gains = playbackGains();
        nextTransport.setGains(gains.muted, gains.solo);
        void nextTransport.seek(current);
      }
    } catch (caught) {
      pause();
      setError(caught instanceof Error ? caught.message : 'Could not change the playback mode.');
    }
  }, [ensureTransport, jobId, pause, playbackGains, result, startAt]);

  const toggleMute = useCallback((instrument: Instrument) => {
    const next = new Set(mutedRef.current);
    if (next.has(instrument)) next.delete(instrument);
    else next.add(instrument);
    mutedRef.current = next;
    setMuted(next);
    if (!swipeReviewRef.current) transportRef.current?.setGains(next, soloRef.current);
  }, []);

  const toggleSolo = useCallback((instrument: Instrument) => {
    const next = new Set(soloRef.current);
    if (next.has(instrument)) next.delete(instrument);
    else next.add(instrument);
    soloRef.current = next;
    setSolo(next);
    if (!swipeReviewRef.current) transportRef.current?.setGains(mutedRef.current, next);
  }, []);

  const toggleDrumMute = useCallback((voice: PreviewVoice) => {
    if (auditionRef.current) pause();
    const next = new Set(drumMutedRef.current);
    if (next.has(voice)) next.delete(voice);
    else next.add(voice);
    drumMutedRef.current = next;
    setDrumMuted(next);
    // A drum switch is also the direct entry into synthesized playback.
    if (!swipeReviewRef.current) changeMode('drum_preview');
    if (modeRef.current === 'drum_preview' && !swipeReviewRef.current) {
      const gains = playbackGains();
      transportRef.current?.setGains(gains.muted, gains.solo);
    }
  }, [changeMode, pause, playbackGains]);

  const toggleDrumSolo = useCallback((voice: PreviewVoice) => {
    if (auditionRef.current) pause();
    const next = new Set(drumSoloRef.current);
    if (next.has(voice)) next.delete(voice);
    else next.add(voice);
    drumSoloRef.current = next;
    setDrumSolo(next);
    // A drum switch is also the direct entry into synthesized playback.
    if (!swipeReviewRef.current) changeMode('drum_preview');
    if (modeRef.current === 'drum_preview' && !swipeReviewRef.current) {
      const gains = playbackGains();
      transportRef.current?.setGains(gains.muted, gains.solo);
    }
  }, [changeMode, pause, playbackGains]);

  useEffect(() => {
    const voices = new Set(result?.events.filter((event) => event.instrument === 'drums' && event.review_status !== 'rejected')
      .map((event) => classifyDrumEvent(event.event_type)) ?? []);
    const nextMuted = new Set([...drumMutedRef.current].filter((voice) => voices.has(voice)));
    const nextSolo = new Set([...drumSoloRef.current].filter((voice) => voices.has(voice)));
    if (nextMuted.size !== drumMutedRef.current.size) {
      drumMutedRef.current = nextMuted;
      setDrumMuted(nextMuted);
    }
    if (nextSolo.size !== drumSoloRef.current.size) {
      drumSoloRef.current = nextSolo;
      setDrumSolo(nextSolo);
    }
    if (modeRef.current === 'drum_preview' && !swipeReviewRef.current) {
      const gains = playbackGains();
      transportRef.current?.setGains(gains.muted, gains.solo);
    }
  }, [playbackGains, result?.events]);

  // Refresh the active transport generation after saved edits without changing review audio.
  useEffect(() => {
    if (!transportRef.current || !result || !jobId) return;
    const swipe = swipeReviewRef.current;
    if (swipe) {
      const sourceMode = swipe.source === 'original' ? 'original' : 'stems';
      const keys = tracksForMode(result, sourceMode);
      if (keys.length === 0) return;
      const key = jobId + ':' + manifestFor(jobId, result, keys).generation;
      if (transportKeyRef.current === key) return;
      const resume = wantsPlaybackRef.current;
      pause();
      const current = positionRef.current;
      if (resume) {
        playSwipeLoop(swipe.range, swipe.source);
      } else {
        try {
          const refreshed = ensureTransport(sourceMode);
          if (refreshed) {
            refreshed.setTrackKeys([swipe.source]);
            refreshed.setLoop(loopRef.current);
            refreshed.setGains(new Set(), new Set());
            void refreshed.seek(current, 0);
          }
        } catch (caught) {
          setError(caught instanceof Error ? caught.message : 'Could not refresh review audio.');
        }
      }
      return;
    }
    if (modeRef.current !== 'drum_preview') return;
    const key = jobId + ':' + buildDrumPreviewManifest(result).generation;
    if (transportKeyRef.current === key) return;
    const current = positionRef.current;
    const resume = wantsPlaybackRef.current && !auditionRef.current;
    pause();
    if (!result.events.some((event) => event.instrument === 'drums' && event.review_status !== 'rejected')) return;
    if (resume) startAt(current);
    else void ensureTransport('drum_preview')?.seek(current);
  }, [ensureTransport, jobId, pause, playSwipeLoop, result, startAt]);

  const updateLoop = useCallback((enabled: boolean, start: number, end: number) => {
    if (swipeReviewRef.current) {
      const previous = swipePreviousLoopRef.current;
      if (previous) swipePreviousLoopRef.current = { ...previous, enabled };
      return;
    }
    if (auditionRef.current) pause();
    const next = { enabled, start, end };
    loopRef.current = next;
    setLoopEnabled(enabled);
    setLoopStart(start);
    setLoopEnd(end);
    transportRef.current?.setLoop(next);
  }, [pause]);

  const changeLoopEnabled = useCallback((enabled: boolean) => {
    updateLoop(enabled, loopStart, loopEnd);
  }, [loopEnd, loopStart, updateLoop]);

  const selectLoop = useCallback((start: number, end: number) => {
    const boundedStart = Math.max(0, start);
    const boundedEnd = Math.min(durationRef.current, end);
    if (boundedEnd - boundedStart < .05) return;
    updateLoop(true, boundedStart, boundedEnd);
    seek(boundedStart);
  }, [seek, updateLoop]);

  const getSwipeWaveform = useCallback(async (range: SwipeAudioRange, bins = 64): Promise<number[]> => {
    if (!jobId || !result) throw new Error('No recording is selected.');
    if (!result.tracks.some((track) => track.instrument === 'drums' && track.available)) {
      throw new Error('The recorded drums stem is not available for this recording.');
    }
    if (!Number.isFinite(range.start) || !Number.isFinite(range.end)) {
      throw new Error('Invalid waveform time range.');
    }
    const bounded = {
      start: Math.max(0, Math.min(range.start, durationRef.current)),
      end: Math.max(0, Math.min(range.end, durationRef.current)),
    };
    if (bounded.end - bounded.start <= 1e-5) throw new Error('Invalid waveform time range.');
    const request = ++swipeWaveformRequestRef.current;
    const trackKeys = tracksForMode(result, 'stems');
    const selected = manifestFor(jobId, result, trackKeys);
    const transport = cacheJobIdRef.current === jobId && transportRef.current
      ? transportRef.current
      : ensureTransport('stems');
    if (!transport) throw new Error('No audio is available for the waveform.');
    const keyPrefix = jobId + ':' + selected.generation;
    const waveform = await transport.getWaveform('drums', bounded, bins, selected.manifest, keyPrefix);
    if (request !== swipeWaveformRequestRef.current) throw abortError();
    return waveform;
  }, [ensureTransport, jobId, result]);

  const playReviewLoop = useCallback((event: EventItem) => {
    const start = Math.max(0, event.timestamp - .25);
    const end = Math.min(durationRef.current, Math.max(event.timestamp + .75, start + .1));
    updateLoop(true, start, end);
    startAt(start);
  }, [startAt, updateLoop]);

  const clearError = useCallback(() => {
    setError(null);
    transportRef.current?.clearError();
  }, []);

  useEffect(() => {
    const end = result?.duration ?? 0;
    const nextLoop = { enabled: false, start: 0, end };
    loopRef.current = nextLoop;
    setLoopEnd(end);
    setLoopStart(0);
    setLoopEnabled(false);
    updatePosition(0);
    setMuted(new Set());
    setSolo(new Set());
    mutedRef.current = new Set();
    soloRef.current = new Set();
    setDrumMuted(new Set());
    setDrumSolo(new Set());
    drumMutedRef.current = new Set();
    drumSoloRef.current = new Set();
    setError(null);
  }, [jobId, result?.duration, updatePosition]);

  useEffect(() => {
    clearAudition();
    swipeReviewRef.current = null;
    swipePreviousLoopRef.current = null;
    swipeWaveformRequestRef.current += 1;
    modeRef.current = 'stems';
    setMode('stems');
    wantsPlaybackRef.current = false;
    setBuffering(false);
    setPlaying(false);
  }, [clearAudition, jobId]);

  useEffect(() => {
    return () => {
      operationRef.current += 1;
      auditionRef.current = null;
      swipeReviewRef.current = null;
      swipePreviousLoopRef.current = null;
      swipeWaveformRequestRef.current += 1;
      wantsPlaybackRef.current = false;
      transportRef.current?.dispose();
      transportRef.current = null;
      transportKeyRef.current = null;
      cacheRef.current?.dispose();
      cacheRef.current = null;
      cacheJobIdRef.current = null;
      const context = contextRef.current;
      contextRef.current = null;
      if (context && context.state !== 'closed') void context.close();
    };
  }, [jobId]);

  useEffect(() => {
    if (!playing && !buffering) return;
    let frame = 0;
    const tick = () => {
      const transport = transportRef.current;
      if (!transport) return;
      const snapshot = transport.tick();
      if (snapshot.playing || snapshot.buffering) frame = window.requestAnimationFrame(tick);
    };
    frame = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(frame);
  }, [buffering, playing]);

  return {
    position,
    auditioningEventId,
    auditionSource,
    auditionEvent,
    playing,
    buffering,
    readyTracks: bufferProgress.ready,
    totalTracks: bufferProgress.total,
    error,
    mode,
    muted,
    solo,
    drumMuted,
    drumSolo,
    toggleDrumMute,
    toggleDrumSolo,
    loopEnabled,
    loopStart,
    loopEnd,
    togglePlayback,
    pause,
    stop,
    seek,
    changeMode,
    toggleMute,
    toggleSolo,
    setLoopEnabled: changeLoopEnabled,
    selectLoop,
    playReviewLoop,
    prepareSwipePlayback,
    playSwipeLoop,
    getSwipeWaveform,
    stopSwipeReview,
    clearError,
  };
}
