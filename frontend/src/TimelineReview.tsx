import { Fragment, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties, KeyboardEvent, PointerEvent } from 'react';
import { Flag, HelpCircle, X } from 'lucide-react';
import { buildBeatReferenceGrid, classifyDrumEvent, groupDrumEvents } from './timelineHelpers';
import type { DrumLane } from './timelineHelpers';
import { beatGridDetail, groupHits, isUncertain, nextUncertain } from './reviewTimeline';
import { buildPlayheadIndex, eventsAtPlayhead } from './playheadEvents';
import type { PreviewVoice } from './drumPreview';
import type { AnalysisResult, EventItem, Instrument } from './types';
import './timelineReviewEffects.css';

export const TRACKS: { key: Instrument; label: string; color: string }[] = [
  { key: 'vocals', label: 'Vocals', color: '#62dfc4' },
  { key: 'drums', label: 'Drums', color: '#ff9d6d' },
  { key: 'bass', label: 'Bass', color: '#70b9ff' },
  { key: 'guitar', label: 'Guitar', color: '#f28ad3' },
  { key: 'piano', label: 'Piano', color: '#a995ff' },
  { key: 'other', label: 'Other', color: '#b4d68a' },
];

const DRUMS: Record<DrumLane, { label: string; color: string }> = {
  kick: { label: 'Kick', color: '#ff8688' },
  snare: { label: 'Snare', color: '#c7a3ff' },
  hi_hat: { label: 'Hi-hat', color: '#f6ce72' },
  other: { label: 'Percussion', color: '#78d7f2' },
  unknown: { label: 'Unknown hit', color: '#dfbcab' },
};

export function formatTime(seconds: number, decimals = 0): string {
  if (!Number.isFinite(seconds)) return '0:00';
  const safe = Math.max(0, seconds);
  let minutes = Math.floor(safe / 60);
  let secondsPart = safe % 60;
  if (Number(secondsPart.toFixed(decimals)) >= 60) {
    minutes += 1;
    secondsPart = 0;
  }
  return minutes + ':' + secondsPart.toFixed(decimals).padStart(decimals ? 3 + decimals : 2, '0');
}

function isPreviewVoice(lane: DrumLane): lane is PreviewVoice {
  return lane === 'kick' || lane === 'snare' || lane === 'hi_hat';
}

function playbackEventName(event: EventItem): string {
  if (event.instrument === 'drums') {
    const lane = classifyDrumEvent(event.event_type);
    if (lane === 'kick' || lane === 'snare') return DRUMS[lane].label;
    if (event.event_type === 'open_hi_hat') return 'Open hi-hat';
    if (event.event_type === 'closed_hi_hat') return 'Closed hi-hat';
    if (lane === 'hi_hat') return DRUMS.hi_hat.label;
    if (lane === 'unknown') return DRUMS.unknown.label;
    return event.event_type.replaceAll('_', ' ').replace(/^./, (character) => character.toUpperCase());
  }
  const instrument = TRACKS.find((track) => track.key === event.instrument)?.label ?? event.instrument;
  const kind = event.event_type === 'activity' ? 'activity' : event.event_type === 'note' ? 'note' : 'onset';
  return instrument + ' ' + kind;
}

function playbackNames(events: EventItem[]): string {
  const counts = new Map<string, number>();
  for (const event of events) {
    const name = playbackEventName(event);
    counts.set(name, (counts.get(name) ?? 0) + 1);
  }
  return [...counts].map(([name, count]) => name + (count > 1 ? ' ×' + count : '')).join(' + ');
}

const MAX_ZOOM = 64;
const MIN_LOOP_SECONDS = 0.05;
const TIME_STEPS = [.25, .5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600];

type Range = { start: number; end: number };
type Gesture = { pointer: number; x: number; start: number; moved: boolean };
type Lane = {
  key: string;
  label: string;
  color: string;
  peaks?: number[];
  instrument?: Instrument;
  drum?: DrumLane;
  recordedContext?: boolean;
};

type Props = {
  active?: boolean;
  buffering?: boolean;
  reveal?: { timestamp: number; token: number } | null;
  result: AnalysisResult;
  position: number;
  playing: boolean;
  seek: (position: number) => void;
  mode: 'stems' | 'original' | 'drum_preview';
  muted: Set<Instrument>;
  solo: Set<Instrument>;
  toggleMute: (instrument: Instrument) => void;
  toggleSolo: (instrument: Instrument) => void;
  drumMuted: Set<PreviewVoice>;
  drumSolo: Set<PreviewVoice>;
  toggleDrumMute: (voice: PreviewVoice) => void;
  toggleDrumSolo: (voice: PreviewVoice) => void;
  auditionSource: Instrument | 'original' | 'drum_preview' | null;
  loop: Range | null;
  onLoop: (start: number, end: number) => void;
  settingBar: boolean;
  anchorIndex: number | null;
  onAnchor: (index: number) => void;
  selectedEventId: string | null;
  auditioningEventId: string | null;
  guideOpen: boolean;
  setGuideOpen: (open: boolean) => void;
  onSelectEvent: (event: EventItem) => void;
  onSelectGroup: (events: EventItem[]) => void;
};

function waveformPath(peaks: number[]): string {
  if (!peaks.length) return '';
  const reaches = peaks.map((raw) => {
    const peak = Number.isFinite(raw) ? Math.min(1, Math.max(0, raw)) : 0;
    return Math.max(.35, peak * 44);
  });
  const step = 1000 / reaches.length;
  const upper = reaches.map((reach, index) =>
    'V' + (50 - reach).toFixed(2) + 'H' + ((index + 1) * step).toFixed(3)).join('');
  const lower = reaches.reverse().map((reach, index) =>
    'V' + (50 + reach).toFixed(2) + 'H' + (1000 - (index + 1) * step).toFixed(3)).join('');
  return 'M0 50' + upper + lower + 'Z';
}

export function ReviewTimeline({
  active = true, buffering = false, reveal, result, position, playing, seek, mode, muted, solo, toggleMute, toggleSolo,
  drumMuted, drumSolo, toggleDrumMute, toggleDrumSolo, auditionSource, loop, onLoop,
  settingBar, anchorIndex, onAnchor, selectedEventId, auditioningEventId, guideOpen, setGuideOpen, onSelectEvent, onSelectGroup,
}: Props) {
  const viewportRef = useRef<HTMLDivElement>(null);
  const headingRef = useRef<HTMLDivElement>(null);
  const rulerRef = useRef<HTMLDivElement>(null);
  const overviewRef = useRef<HTMLDivElement>(null);
  const guideRef = useRef<HTMLDivElement>(null);
  const overviewDragRef = useRef<{ pointer: number; x: number; scroll: number } | null>(null);
  const followPlaybackRef = useRef(true);
  const [scrollLeft, setScrollLeft] = useState(0);
  const [rulerMode, setRulerMode] = useState<'bars' | 'time'>('bars');
  const [uncertainFocus, setUncertainFocus] = useState<string | null>(null);
  const lastUncertainRef = useRef<string | null>(null);
  const panRef = useRef<Gesture | null>(null);
  const rulerGestureRef = useRef<Gesture | null>(null);
  const zoomAnchorRef = useRef<{ time: number; offset: number } | null>(null);
  const [fitWidth, setFitWidth] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [draftLoop, setDraftLoop] = useState<Range | null>(null);
  const [panning, setPanning] = useState(false);
  const lastRevealRef = useRef<number | null>(null);
  const width = fitWidth * zoom;
  const scale = result.duration > 0 ? width / result.duration : 0;
  const lastPosition = useRef(position);
  const activeRange = draftLoop ?? loop;

  useLayoutEffect(() => {
    const viewport = viewportRef.current;
    const heading = headingRef.current;
    if (!viewport || !heading) return;
    const measure = () => setFitWidth(Math.max(0, viewport.clientWidth - heading.offsetWidth));
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(viewport);
    observer.observe(heading);
    return () => observer.disconnect();
  }, []);

  const lanes = useMemo<Lane[]>(() => {
    const available = new Map(result.tracks.filter((track) => track.available).map((track) => [track.instrument, track]));
    const drumEvents = groupDrumEvents(result.events.filter((event) => event.instrument === 'drums'));
    const hasDrumEvents = Object.values(drumEvents).some((events) => events.length > 0);
    const rows: Lane[] = [];
    for (const track of TRACKS) {
      const stem = available.get(track.key);
      const previewDrums = track.key === 'drums' && mode === 'drum_preview' && hasDrumEvents;
      if (!stem && !previewDrums) continue;
      rows.push({
        ...track,
        instrument: track.key,
        peaks: stem?.peaks,
        recordedContext: track.key === 'drums' && mode === 'drum_preview' && !!stem?.peaks.length,
      });
      if (track.key === 'drums') {
        for (const drum of ['kick', 'snare', 'hi_hat', 'other', 'unknown'] as const) {
          if (drumEvents[drum].length > 0) rows.push({ ...DRUMS[drum], key: 'drum-' + drum, drum });
        }
      }
    }
    return rows;
  }, [mode, result.events, result.tracks]);

  const overviewPath = useMemo(() => waveformPath(result.waveform), [result.waveform]);
  const reviewEvents = useMemo(() => {
    const available = new Set(result.tracks.filter((track) => track.available).map((track) => track.instrument));
    return result.events.filter((event) => available.has(event.instrument)
      || (mode === 'drum_preview' && event.instrument === 'drums'));
  }, [mode, result.events, result.tracks]);
  const uncertain = useMemo(() => reviewEvents.filter(isUncertain), [reviewEvents]);
  useEffect(() => {
    if (!uncertain.some((event) => event.id === uncertainFocus)) {
      setUncertainFocus(null);
    }
  }, [uncertain, uncertainFocus]);

  const playableDrums = useMemo(() => {
    const playable = new Set<PreviewVoice>();
    for (const event of result.events) {
      if (event.instrument !== 'drums') continue;
      const voice = classifyDrumEvent(event.event_type);
      if (isPreviewVoice(voice)) playable.add(voice);
    }
    return playable;
  }, [result.events]);

  const playbackEvents = useMemo(() => {
    const renderedInstruments = new Set(lanes.flatMap((lane) => lane.instrument ? [lane.instrument] : []));
    const auditionedEvent = auditioningEventId ? result.events.find((event) => event.id === auditioningEventId) : null;
    return reviewEvents.filter((event) => {
      if (event.instrument === 'drums') {
        const voice = classifyDrumEvent(event.event_type);
        if (!lanes.some((lane) => lane.drum === voice)) return false;
        if (auditionSource === 'original') return !auditioningEventId || event.id === auditioningEventId;
        if (auditionSource === 'drum_preview') {
          return !!auditionedEvent && event.id === auditionedEvent.id;
        }
        if (auditionSource) return auditionSource === 'drums'
          && (!auditioningEventId || event.id === auditioningEventId);
        if (mode === 'drum_preview') {
          return !drumMuted.has(voice) && (!drumSolo.size || drumSolo.has(voice));
        }
        return mode === 'original' || (!muted.has('drums') && (!solo.size || solo.has('drums')));
      }
      if (!renderedInstruments.has(event.instrument)) return false;
      if (auditionSource === 'original') return !auditioningEventId || event.id === auditioningEventId;
      if (auditionSource === 'drum_preview') return false;
      if (auditionSource) return event.instrument === auditionSource
        && (!auditioningEventId || event.id === auditioningEventId);
      return mode === 'original' || (!muted.has(event.instrument) && (!solo.size || solo.has(event.instrument)));
    });
  }, [auditionSource, auditioningEventId, drumMuted, drumSolo, lanes, mode, muted, result.events, reviewEvents, solo]);

  const playheadIndex = useMemo(() => buildPlayheadIndex(playbackEvents), [playbackEvents]);
  const downbeatIndex = useMemo(() => buildPlayheadIndex(result.downbeats.flatMap((timestamp, index) =>
    Number.isFinite(timestamp) && timestamp >= 0
      ? [{ id: 'downbeat-' + index, timestamp, duration: 0, instrument: 'downbeat', event_type: 'downbeat' }]
      : [])), [result.downbeats]);
  const eventsNow = active && !settingBar && !buffering ? eventsAtPlayhead(playheadIndex, position) : [];
  const downbeatActive = active && !settingBar && !buffering && eventsAtPlayhead(downbeatIndex, position).length > 0;
  const liveKey = eventsNow.map((event) => event.id).join(',');
  // Keep the static lane rows out of frame-by-frame work between event onsets.
  const activeEventIds = useMemo(() => new Set(eventsNow.map((event) => event.id)), [playheadIndex, liveKey]);
  const activeInstruments = useMemo(() => new Set(eventsNow.map((event) => event.instrument)), [playheadIndex, liveKey]);
  const liveByLane = useMemo(() => new Map(lanes.map((lane) => [
    lane.key,
    eventsNow.filter((event) => lane.drum
      ? event.instrument === 'drums' && classifyDrumEvent(event.event_type) === lane.drum
      : lane.instrument !== 'drums' && event.instrument === lane.instrument),
  ] as const)), [playheadIndex, liveKey, lanes]);
  const rowSizes = useMemo(() => lanes.map((lane) => lane.drum ? 'minmax(36px, .58fr)' : 'minmax(54px, 1fr)').join(' '), [lanes]);
  const liveLabelWidth = Math.max(32, Math.min(190, fitWidth - 12));
  const liveLabelX = Math.max(scrollLeft + 6, Math.min(position * scale + 12, scrollLeft + fitWidth - liveLabelWidth - 6));
  const playheadInView = position * scale >= scrollLeft && position * scale <= scrollLeft + fitWidth;

  const navigate = useCallback((time: number) => {
    followPlaybackRef.current = true;
    seek(time);
  }, [seek]);

  const paths = useMemo(() => new Map(lanes.map((lane) => [lane.key, waveformPath(lane.peaks ?? [])])), [lanes]);
  const groupedEvents = useMemo(() => {
    const drums = groupDrumEvents(result.events.filter((event) => event.instrument === 'drums'));
    const byLane = new Map(lanes.map((lane) => [
      lane.key,
      lane.drum ? groupHits(drums[lane.drum], scale) :
        lane.instrument && lane.instrument !== 'drums'
          ? result.events.filter((event) => event.instrument === lane.instrument).map((event) => [event])
          : [],
    ] as const));
    return byLane;
  }, [lanes, result.events, scale]);

  const referenceGrid = useMemo(() => buildBeatReferenceGrid(result.beats, result.downbeats, result.grid),
    [result.beats, result.downbeats, result.grid]);
  const detail = useMemo(() => beatGridDetail(result.beats, scale), [result.beats, scale]);
  const barNumbers = useMemo(() => new Map(referenceGrid.barStartIndices.map((index, bar) => [index, bar + 1])), [referenceGrid]);
  const beats = useMemo(() => result.beats.flatMap((time, index) =>
    Number.isFinite(time) && time >= 0 && time <= result.duration ? [{ time, index }] : []),
  [result.beats, result.duration]);
  const canToggleRuler = result.grid.source === 'human' && result.grid.first_downbeat_index != null;
  const showBarNumbers = !settingBar && barNumbers.size > 0 && (canToggleRuler ? rulerMode === 'bars' : detail.showCounts);
  const barTicks = useMemo(() => {
    let previousX = -Infinity;
    return beats.filter(({ index, time }) => {
      if (!barNumbers.has(index) || time * scale - previousX < 86) return false;
      previousX = time * scale;
      return true;
    });
  }, [beats, barNumbers, scale]);
  const tickStep = TIME_STEPS.find((step) => step * scale >= 96) ?? TIME_STEPS[TIME_STEPS.length - 1];
  const ticks = useMemo(() => Array.from({ length: Math.ceil(result.duration / tickStep) }, (_, index) => index * tickStep),
    [result.duration, tickStep]);

  const changeZoom = useCallback((next: number, time: number, center = false) => {
    const viewport = viewportRef.current;
    if (!viewport || !scale || next === zoom) return;
    followPlaybackRef.current = false;
    const currentOffset = time * scale - viewport.scrollLeft;
    const visible = currentOffset >= 0 && currentOffset <= fitWidth;
    zoomAnchorRef.current = {
      time: visible || center ? time : (viewport.scrollLeft + fitWidth / 2) / scale,
      offset: visible && !center ? currentOffset : fitWidth / 2,
    };
    setZoom(next);
  }, [fitWidth, scale, zoom]);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport || !scale) return;
    const wheel = (event: WheelEvent) => {
      if (!event.ctrlKey) return;
      event.preventDefault();
      if (settingBar) return;
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewport.clientHeight : 1;
      const delta = Math.max(-200, Math.min(200, event.deltaY * unit));
      const offset = Math.max(0, Math.min(fitWidth, event.clientX - viewport.getBoundingClientRect().left - (headingRef.current?.offsetWidth ?? 0)));
      changeZoom(Math.max(1, Math.min(MAX_ZOOM, zoom * Math.exp(-delta * .005))), (viewport.scrollLeft + offset) / scale);
    };
    viewport.addEventListener('wheel', wheel, { passive: false });
    return () => viewport.removeEventListener('wheel', wheel);
  }, [changeZoom, fitWidth, scale, settingBar, zoom]);

  useEffect(() => {
    if (playing) followPlaybackRef.current = true;
  }, [playing]);

  const jumpUncertain = () => {
    const event = nextUncertain(reviewEvents, position, lastUncertainRef.current ?? undefined);
    if (!event) return;
    lastUncertainRef.current = event.id;
    setUncertainFocus(event.id);
    navigate(event.timestamp);
    if (viewportRef.current) viewportRef.current.scrollLeft = event.timestamp * scale - fitWidth / 2;
  };

  useEffect(() => {
    if (!guideOpen) return;
    const onPointerDown = (event: globalThis.PointerEvent) => {
      if (!guideRef.current?.contains(event.target as Node)) {
        setGuideOpen(false);
      }
    };
    document.addEventListener('pointerdown', onPointerDown);
    return () => document.removeEventListener('pointerdown', onPointerDown);
  }, [guideOpen, setGuideOpen]);

  const overviewDown = (event: PointerEvent<HTMLDivElement>) => {
    const viewport = viewportRef.current;
    if (!viewport || event.button !== 0) return;
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(bounds.width, event.clientX - bounds.left));
    if (zoom === 1) {
      navigate((x / bounds.width) * result.duration);
      return;
    }
    const windowLeft = viewport.scrollLeft / width * bounds.width;
    const windowWidth = bounds.width / zoom;
    followPlaybackRef.current = false;
    if (x < windowLeft || x > windowLeft + windowWidth) {
      viewport.scrollLeft = x / bounds.width * width - fitWidth / 2;
    }
    overviewDragRef.current = { pointer: event.pointerId, x: event.clientX, scroll: viewport.scrollLeft };
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const overviewMove = (event: PointerEvent<HTMLDivElement>) => {
    const drag = overviewDragRef.current;
    if (!drag || drag.pointer !== event.pointerId || !viewportRef.current) return;
    const bounds = event.currentTarget.getBoundingClientRect();
    viewportRef.current.scrollLeft = drag.scroll + (event.clientX - drag.x) / bounds.width * width;
  };

  const overviewEnd = () => { overviewDragRef.current = null; };

  const overviewKeys = (event: KeyboardEvent<HTMLDivElement>) => {
    const viewport = viewportRef.current;
    if (!viewport || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    followPlaybackRef.current = false;
    if (event.key === 'Home') viewport.scrollLeft = 0;
    else if (event.key === 'End') viewport.scrollLeft = width;
    else viewport.scrollLeft += (event.key === 'ArrowLeft' ? -1 : 1) * fitWidth * .25;
  };

  useLayoutEffect(() => {
    const viewport = viewportRef.current;
    const anchor = zoomAnchorRef.current;
    if (!viewport || !anchor) return;
    viewport.scrollLeft = zoom === 1 ? 0 : anchor.time * scale - anchor.offset;
    zoomAnchorRef.current = null;
  }, [scale, zoom]);

  useEffect(() => {
    if (!settingBar || !scale || detail.showCounts || zoom === MAX_ZOOM) return;
    // Give the beat buttons enough space to be selected individually.
    let next = zoom;
    while (next < MAX_ZOOM && !beatGridDetail(result.beats, scale * next / zoom).showCounts) {
      next = Math.min(next * 2, MAX_ZOOM);
    }
    changeZoom(next, position, true);
  }, [settingBar, scale, detail.showCounts]); // Zoom once as the ruler enters beat picking.

  useLayoutEffect(() => {
    const viewport = viewportRef.current;
    if (!active || !reveal || !viewport || viewport.clientWidth === 0 || !scale || lastRevealRef.current === reveal.token) return;
    const timestamp = Math.max(0, Math.min(result.duration, reveal.timestamp));
    viewport.scrollLeft = Math.max(0, Math.min(width - fitWidth, timestamp * scale - fitWidth * .35));
    followPlaybackRef.current = false;
    lastRevealRef.current = reveal.token;
  }, [active, fitWidth, reveal, result.duration, scale, width]);

  useEffect(() => {
    const viewport = viewportRef.current;
    const changed = Math.abs(lastPosition.current - position) > .01;
    lastPosition.current = position;
    if (!active || !followPlaybackRef.current || !viewport || !scale || zoom === 1 || panning || rulerGestureRef.current || (!playing && !changed)) return;
    const x = position * scale;
    if (x < viewport.scrollLeft || x >= viewport.scrollLeft + fitWidth - 6) {
      viewport.scrollLeft = x - fitWidth * .12;
    }
  }, [active, fitWidth, panning, playing, position, scale, zoom]);

  const timeAt = useCallback((clientX: number) => {
    const left = rulerRef.current?.getBoundingClientRect().left ?? clientX;
    return scale > 0 ? Math.max(0, Math.min(result.duration, (clientX - left) / scale)) : 0;
  }, [result.duration, scale]);

  const beginRuler = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || settingBar) return;
    rulerGestureRef.current = { pointer: event.pointerId, x: event.clientX, start: timeAt(event.clientX), moved: false };
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const moveRuler = (event: PointerEvent<HTMLDivElement>) => {
    const gesture = rulerGestureRef.current;
    if (!gesture || gesture.pointer !== event.pointerId) return;
    if (!gesture.moved && Math.abs(event.clientX - gesture.x) < 5) return;
    gesture.moved = true;
    const time = timeAt(event.clientX);
    setDraftLoop({ start: Math.min(gesture.start, time), end: Math.max(gesture.start, time) });
  };

  const endRuler = (event: PointerEvent<HTMLDivElement>) => {
    const gesture = rulerGestureRef.current;
    rulerGestureRef.current = null;
    setDraftLoop(null);
    if (!gesture || gesture.pointer !== event.pointerId || event.type !== 'pointerup') return;
    const time = timeAt(event.clientX);
    if (gesture.moved) {
      if (Math.abs(time - gesture.start) >= MIN_LOOP_SECONDS) onLoop(Math.min(gesture.start, time), Math.max(gesture.start, time));
    } else navigate(time);
  };

  const beginPan = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || (event.target as Element).closest('button, .ruler-row, .track-label')) return;
    const viewport = event.currentTarget;
    if (event.clientY >= viewport.getBoundingClientRect().top + viewport.clientHeight) return;
    followPlaybackRef.current = false;
    panRef.current = { pointer: event.pointerId, x: event.clientX, start: viewport.scrollLeft, moved: false };
  };

  const movePan = (event: PointerEvent<HTMLDivElement>) => {
    const pan = panRef.current;
    if (!pan || pan.pointer !== event.pointerId) return;
    const delta = event.clientX - pan.x;
    if (!pan.moved && Math.abs(delta) < 5) return;
    if (!pan.moved) {
      pan.moved = true;
      setPanning(true);
      event.currentTarget.setPointerCapture(event.pointerId);
    }
    event.currentTarget.scrollLeft = pan.start - delta;
  };

  const endPan = (event: PointerEvent<HTMLDivElement>) => {
    const pan = panRef.current;
    if (!pan || pan.pointer !== event.pointerId) return;
    if (!pan.moved && event.type === 'pointerup' && (event.target as Element).closest('.track-lane')) navigate(timeAt(event.clientX));
    panRef.current = null;
    setPanning(false);
  };

  const rulerKeys = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.target !== event.currentTarget || settingBar || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const step = zoom > 4 ? .25 : 1;
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? result.duration
      : Math.min(result.duration, Math.max(0, position + (event.key === 'ArrowLeft' ? -step : step)));
    if (event.shiftKey && Math.abs(next - position) >= MIN_LOOP_SECONDS) {
      onLoop(Math.min(next, position), Math.max(next, position));
    } else navigate(next);
  };

  const laneElements = useMemo(() => lanes.map((lane, row) => {
    const parentInstrument = lane.instrument ?? (lane.drum ? 'drums' : undefined);
    const drumVoice = lane.drum && isPreviewVoice(lane.drum) ? lane.drum : null;
    const silenced = (mode === 'stems' && !!parentInstrument
      && (muted.has(parentInstrument) || (solo.size > 0 && !solo.has(parentInstrument))))
      || (mode === 'drum_preview' && !!drumVoice
        && (drumMuted.has(drumVoice) || (drumSolo.size > 0 && !drumSolo.has(drumVoice))));
    const playbackActive = lane.drum
      ? !!liveByLane.get(lane.key)?.length
      : !!lane.instrument && activeInstruments.has(lane.instrument);
    return (
      <Fragment key={lane.key}>
        <div className={'track-label' + (lane.drum ? ' track-child' : '') + (silenced ? ' is-silenced' : '')}
          data-playback-active={playbackActive}
          style={{ '--track': lane.color, gridRow: row + 2 } as CSSProperties}>
          <span className="track-swatch" />
          <span className="track-name">{lane.label}</span>
          {mode === 'drum_preview' && lane.instrument === 'drums' && <span className="track-mode-chip">Preview</span>}
          {lane.drum && isPreviewVoice(lane.drum) ? (
            <div className="track-controls track-child-controls">
              <button type="button" className="mini-control mini-control--drum" data-control="solo"
                title={mode === 'drum_preview' ? 'Solo synthesized ' + lane.label + ' hits' : 'Switch to Drum preview and solo ' + lane.label + ' hits'}
                aria-label={'Solo ' + lane.label} aria-pressed={drumSolo.has(lane.drum)}
                disabled={!playableDrums.has(lane.drum)} onClick={() => toggleDrumSolo(lane.drum!)}>S</button>
              <button type="button" className="mini-control mini-control--drum" data-control="mute"
                title={mode === 'drum_preview' ? 'Mute synthesized ' + lane.label + ' hits' : 'Switch to Drum preview and mute ' + lane.label + ' hits'}
                aria-label={'Mute ' + lane.label} aria-pressed={drumMuted.has(lane.drum)}
                disabled={!playableDrums.has(lane.drum)} onClick={() => toggleDrumMute(lane.drum!)}>M</button>
            </div>
          ) : lane.instrument && !(lane.instrument === 'drums' && mode === 'drum_preview') && (
            <div className="track-controls">
              <button type="button" className="mini-control" data-control="solo"
                title={mode !== 'stems' ? 'Switch to Stems mode to Solo tracks' : (lane.instrument === 'drums' ? 'Solo Drums — hear only the shared drum stem' : 'Solo ' + lane.label + ' — hear only this stem')}
                aria-label={'Solo ' + lane.label} aria-pressed={solo.has(lane.instrument)}
                disabled={mode !== 'stems'} onClick={() => toggleSolo(lane.instrument!)}>S</button>
              <button type="button" className="mini-control" data-control="mute"
                title={mode !== 'stems' ? 'Switch to Stems mode to Mute tracks' : (lane.instrument === 'drums' ? 'Mute Drums — silence the shared drum stem' : 'Mute ' + lane.label + ' — silence this stem')}
                aria-label={'Mute ' + lane.label} aria-pressed={muted.has(lane.instrument)}
                disabled={mode !== 'stems'} onClick={() => toggleMute(lane.instrument!)}>M</button>
            </div>
          )}
        </div>
        <div className={'track-lane' + (lane.drum ? ' drum-lane' : '') + (lane.recordedContext ? ' track-lane--recorded-context' : '') + (silenced ? ' is-silenced' : '')}
          style={{ '--track': lane.color, gridRow: row + 2 } as CSSProperties}>
          {lane.recordedContext && <span className="recorded-context-note">Recorded waveform · visual reference</span>}
          {paths.get(lane.key) && <svg className="waveform" viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">
            <path d={paths.get(lane.key)} />
          </svg>}
          {groupedEvents.get(lane.key)?.map((group) => {
            const hit = group[0];
            const x = hit.timestamp * scale;
            if (group.length > 1) {
              const end = group[group.length - 1].timestamp;
              return <button type="button" key={hit.id} className="hit-group" style={{ left: x, width: Math.max(6, (end - hit.timestamp) * scale + 2) }}
                aria-label={lane.label + ' hit group at ' + formatTime(hit.timestamp, 2)}
                data-playback-active={group.some((event) => activeEventIds.has(event.id))}
                data-uncertain-focus={group.some((event) => event.id === uncertainFocus)}
                title={'Dim striped block = nearby hits grouped together. ' + (zoom === MAX_ZOOM ? 'Click to choose a hit.' : 'Click to zoom in.')}
                onClick={(event) => {
                  if (zoom === MAX_ZOOM || end === hit.timestamp) onSelectGroup(group);
                  else changeZoom(Math.min(MAX_ZOOM, Math.max(zoom * 4, 8)), event.detail ? timeAt(event.clientX) : hit.timestamp, true);
                }} />;
            }
            const region = !lane.drum && hit.duration > 0;
            const selected = hit.id === selectedEventId;
            const type = hit.event_type.replaceAll('hi_hat', 'hi-hat').replaceAll('_', ' ');
            const name = lane.drum ? type : lane.label + ' ' + type;
            return <button type="button" key={hit.id}
              className={(region ? 'activity-region' : 'event-marker') + (hit.id === auditioningEventId ? ' is-auditioning' : '')}
              style={{ left: x, width: region ? Math.min(width - x, hit.duration * scale) : undefined }}
              title={type + ' at ' + formatTime(hit.timestamp, 2) + (hit.verified ? ' · Outline = verified' : ' · Bright = individual unverified hit')}
              aria-label={name + ' at ' + formatTime(hit.timestamp, 2)}
              aria-pressed={selected} data-verified={hit.verified} data-uncertain-focus={hit.id === uncertainFocus}
              data-playback-active={activeEventIds.has(hit.id)} data-event-id={hit.id}
              onClick={() => onSelectEvent(hit)} />;
          })}
        </div>
      </Fragment>
    );
  }), [
    activeEventIds, activeInstruments, auditioningEventId, changeZoom, drumMuted, drumSolo, groupedEvents, lanes,
    liveByLane, mode, muted, onSelectEvent, onSelectGroup, paths, playableDrums, scale, selectedEventId, solo,
    timeAt, toggleDrumMute, toggleDrumSolo, toggleMute, toggleSolo, uncertainFocus, width, zoom,
  ]);

  const renderRange = () => activeRange && (
    <div className="ruler-loop" aria-hidden="true"
      style={{ left: activeRange.start * scale, width: (activeRange.end - activeRange.start) * scale }} />
  );

  return (
    <section className="timeline-card" aria-label="Multitrack timeline"
      data-playing={playing && !buffering && active} data-downbeat-active={downbeatActive}>
      <div className="timeline-heading">
        <div className="timeline-title">
          <h2>Timeline</h2>
          <button className="button uncertain-next" disabled={!uncertain.length}
            title="Jump to the next hit that the detector was unsure about"
            onClick={jumpUncertain}><i />Next unsure hit ({uncertain.length})</button>
          <div className="guide-anchor" ref={guideRef}>
            <button
              type="button"
              className="guide-trigger"
              aria-expanded={guideOpen}
              aria-controls="timeline-guide-popover"
              title="Shortcuts and marker guide"
              onClick={() => setGuideOpen(!guideOpen)}
            >
              <HelpCircle size={14} aria-hidden="true" />
              <span>Help</span>
            </button>
            {guideOpen && (
              <section className="hit-legend-popover" id="timeline-guide-popover" aria-label="Help">
                <div className="popover-heading">
                  <h2>Help</h2>
                  <button type="button" className="icon-button" aria-label="Close help" onClick={() => setGuideOpen(false)}><X size={15} /></button>
                </div>
                <div className="guide-section">
                  <h3>Markers</h3>
                  <span><i className="legend-hit" />Solid bar · detected hit (click to listen &amp; edit)</span>
                  <span><i className="legend-hit legend-verified" />Hollow outline · checked hit</span>
                  <span><i className="legend-group" />Striped block · grouped nearby hits (click to zoom in)</span>
                  <span><i className="legend-uncertain" />Yellow ruler mark · unsure hit (low detection confidence)</span>
                </div>
                <div className="guide-section">
                  <h3>Controls</h3>
                  <dl className="guide-shortcuts">
                    <div><dt>Click track</dt><dd>Jump playhead to that time</dd></div>
                    <div><dt>Drag ruler</dt><dd>Loop a section</dd></div>
                    <div><dt>Ctrl + scroll</dt><dd>Zoom in or out</dd></div>
                    <div><dt>S / M</dt><dd>Solo or mute a track (in Stems mode)</dd></div>
                    <div><dt>Set beat grid</dt><dd>Set Bar 1 and 3/4 or 4/4 meter</dd></div>
                  </dl>
                </div>
              </section>
            )}
          </div>
        </div>
        <div className="timeline-tools">
          {canToggleRuler && <div className="mode-switch ruler-mode" role="group" aria-label="Ruler units">
            <button aria-pressed={rulerMode === 'bars'} title="Show bar numbers on the ruler" onClick={() => setRulerMode('bars')}>Bars</button>
            <button aria-pressed={rulerMode === 'time'} title="Show minutes and seconds on the ruler" onClick={() => setRulerMode('time')}>Time</button>
          </div>}
          <span className="ruler-help">{settingBar ? 'Click any beat marker below to set Bar 1' : 'Drag ruler to loop'}</span>
          <label className="zoom-control" title="Ctrl + scroll over the timeline to zoom around the pointer">
            <span>Zoom</span>
            <input aria-label="Timeline zoom" type="range" min="0" max="6" step=".05" value={Math.log2(zoom)}
              aria-valuetext={zoom === 1 ? 'Full song' : zoom.toFixed(1) + ' times'} disabled={settingBar}
              onChange={(event) => changeZoom(2 ** Number(event.target.value), position)} />
            <span className="zoom-value">{zoom.toFixed(1)}×</span>
          </label>
          <button className="button button-secondary fit-button" title="Reset zoom to show the full song" disabled={settingBar || zoom === 1} onClick={() => {
            changeZoom(1, 0);
            if (viewportRef.current) viewportRef.current.scrollLeft = 0;
          }}>Reset</button>
        </div>
      </div>

      <div className="overview-strip">
        <div className="overview-label">
          <strong>{mode === 'drum_preview' ? 'Drum preview' : 'Overview'}</strong>
          <small>{mode === 'drum_preview' ? 'Synthesized hits' : zoom === 1 ? 'Full song · click to seek' : 'Drag window to pan'}</small>
        </div>
        <div ref={overviewRef} className={'overview-wave' + (zoom === 1 ? ' is-fit' : '')} role="slider" tabIndex={0}
          aria-label={zoom === 1 ? 'Song overview seek bar' : 'Zoom window start'} aria-valuemin={0}
          aria-valuemax={Math.max(0, result.duration - result.duration / zoom)}
          aria-valuenow={scale ? scrollLeft / scale : 0}
          aria-valuetext={(scale ? formatTime(scrollLeft / scale, 2) : '0:00') + ' to ' + formatTime(Math.min(result.duration, (scrollLeft + fitWidth) / (scale || 1)), 2)}
          title={zoom === 1 ? 'Click anywhere to jump the playhead. Zoom in to pan a section.' : 'Drag the highlighted window to pan across the song. Arrow keys move by a quarter window.'}
          onPointerDown={overviewDown} onPointerMove={overviewMove} onPointerUp={overviewEnd}
          onPointerCancel={overviewEnd} onLostPointerCapture={overviewEnd} onKeyDown={overviewKeys}>
          <svg className="waveform" viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true"><path d={overviewPath} /></svg>
          <div className="overview-window" style={{ left: (width ? scrollLeft / width * 100 : 0) + '%', width: 100 / zoom + '%' }} aria-hidden="true" />
          <i className="overview-playhead" style={{ left: position / result.duration * 100 + '%' }} aria-hidden="true" />
        </div>
      </div>

      <div ref={viewportRef} className={'timeline-viewport' + (panning ? ' is-panning' : '')}
        onScroll={(event) => setScrollLeft(event.currentTarget.scrollLeft)}
        onPointerDown={beginPan} onPointerMove={movePan} onPointerUp={endPan}
        onPointerCancel={endPan} onLostPointerCapture={endPan} onPointerLeave={(event) => {
          if (panRef.current && !event.currentTarget.hasPointerCapture(event.pointerId)) endPan(event);
        }}>
        <div className="timeline-content" style={{
          '--audio-width': width + 'px',
          '--content-min-height': 56 + lanes.reduce((height, lane) => height + (lane.drum ? 36 : 54), 0) + 'px',
          gridTemplateRows: '56px ' + rowSizes,
        } as CSSProperties}>
          <div ref={headingRef} className="track-label ruler-heading">
            <span>Tracks</span>
            <span>{mode === 'drum_preview' ? 'Drum S / M' : mode === 'stems' ? 'Solo / Mute' : 'Original mix'}</span>
          </div>
          <div ref={rulerRef} className={'ruler-row' + (settingBar ? ' ruler-picking' : '')}
            tabIndex={0} aria-label="Timeline ruler. Drag to loop. Arrow keys seek. Shift and arrow keys set a loop."
            onPointerDown={beginRuler} onPointerMove={moveRuler} onPointerUp={endRuler}
            onPointerCancel={endRuler} onLostPointerCapture={endRuler} onKeyDown={rulerKeys}>
            {renderRange()}
            {showBarNumbers
              ? barTicks.map(({ time, index }) => (
                <span className="ruler-tick ruler-bar" key={index} style={{ left: time * scale }}>Bar {barNumbers.get(index)}</span>
              ))
              : ticks.map((tick) => <span className="ruler-tick" key={tick} style={{ left: tick * scale }}>{formatTime(tick, tickStep < 1 ? 2 : 0)}</span>)}
            {uncertain.map((event) => (
              <span key={event.id} className="uncertain-tick" style={{ left: event.timestamp * scale }}
                role="img" aria-label={'Uncertain ' + event.event_type.replaceAll('_', ' ') + ' at ' + formatTime(event.timestamp, 2)}
                title={'Score ' + event.confidence?.toFixed(3) + ' · ' + formatTime(event.timestamp, 2)} />
            ))}
            {!settingBar && detail.showCounts && referenceGrid.labels.map((label) => (
              <span key={label.kind + '-' + label.beatIndex}
                className={'beat-count ' + (label.barStart ? 'beat-count-bar' : label.kind === 'subdivision' ? 'beat-count-half' : '')}
                style={{ left: label.time * scale }}>{label.text}</span>
            ))}
            {settingBar && beats.map(({ time, index }) => (
              <button type="button" key={index} className="ruler-beat" style={{ left: time * scale }}
                aria-label={'Set bar 1 at ' + formatTime(time, 2)} aria-pressed={anchorIndex === index}
                title={formatTime(time, 2)} onClick={() => onAnchor(index)}>{anchorIndex === index ? <Flag size={14} /> : <span />}</button>
            ))}
            <div className="ruler-playhead" style={{ left: Math.max(1, position * scale) }} aria-hidden="true" />
          </div>

          <div className="timeline-guides" aria-hidden="true">
            {renderRange()}
            {detail.showBeats && beats.map(({ index, time }) => (
              <i key={index} className={barNumbers.has(index) ? 'guide guide-bar' : 'guide'} style={{ left: time * scale }} />
            ))}
            {detail.showEighths && beats.slice(0, -1).map(({ time, index }, next) => (
              <i key={index} className="guide guide-half" style={{ left: (time + beats[next + 1].time) * scale / 2 }} />
            ))}
          </div>

          {laneElements}
          <div className="timeline-live-events" role="group" aria-label="Detected events at the playhead" aria-live="off"
            style={{ gridTemplateRows: rowSizes }}>
            {lanes.map((lane, row) => {
              const current = liveByLane.get(lane.key) ?? [];
              if (!current.length) return null;
              const label = playbackNames(current);
              return <div key={lane.key} className="timeline-live-row" data-lane={lane.key}
                style={{ gridRow: row + 1, '--track': lane.color } as CSSProperties}>
                {current.filter((event) => event.instrument === 'drums' || !['activity', 'note'].includes(event.event_type)).map((event) =>
                  <i key={event.id} className="playback-hit" data-event-id={event.id}
                    style={{ left: event.timestamp * scale }} aria-hidden="true" />)}
                {playheadInView && <span className="timeline-now-label" role="status" aria-live="off"
                  data-event-ids={current.map((event) => event.id).join(',')}
                  style={{ left: liveLabelX, maxWidth: liveLabelWidth }}
                  aria-label={label + ' at ' + formatTime(position, 2)}>
                  <i aria-hidden="true" />{label}
                </span>}
              </div>;
            })}
          </div>
          <div className="timeline-playhead" style={{ left: 'calc(var(--track-width) + ' + Math.max(1, position * scale) + 'px)' }} aria-hidden="true" />
        </div>
      </div>
    </section>
  );
}
