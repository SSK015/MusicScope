import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useId,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import type { EventItem } from './types';
import './swipeCard.css';

export type SwipeDecision = 'accept' | 'reject';
export type SwipeCardHandle = { decide: (decision: SwipeDecision) => void };
export type SwipeCardProps = {
  event: EventItem;
  laneLabel: string;
  laneColor: string;
  barLabel: string;
  score: number | null;
  scoreLabel?: string;
  waveform: number[];
  waveformAvailable: boolean;
  range: { start: number; end: number };
  position: number;
  busy: boolean;
  onDecision: (decision: SwipeDecision) => void;
  onDragState?: (dragging: boolean) => void;
};

type Gesture = {
  pointerId: number;
  startX: number;
  startY: number;
  width: number;
  axis: 'pending' | 'horizontal';
};
type MotionPhase = 'idle' | 'dragging' | 'exit';

const COMMIT_ANIMATION_MS = 210;
const AXIS_LOCK_DISTANCE = 7;
const SWIPE_THRESHOLD = 0.3;

function formatTimestamp(seconds: number): string {
  const safe = Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
  const minutes = Math.floor(safe / 60);
  return minutes + ':' + (safe - minutes * 60).toFixed(2).padStart(5, '0');
}

function displayEventType(eventType: string): string {
  return eventType.trim().replaceAll('hi_hat', 'hi-hat').replaceAll('_', ' ');
}

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.min(maximum, Math.max(minimum, value));
}

function reduceWaveform(bins: number[]): number[] {
  if (bins.length <= 128) return bins;
  const bucketCount = 128;
  return Array.from({ length: bucketCount }, (_, index) => {
    const start = Math.floor(index * bins.length / bucketCount);
    const end = Math.max(start + 1, Math.floor((index + 1) * bins.length / bucketCount));
    let peak = 0;
    for (let cursor = start; cursor < end; cursor += 1) {
      const value = Number(bins[cursor]);
      if (Number.isFinite(value)) peak = Math.max(peak, Math.abs(value));
    }
    return peak;
  });
}

export const SwipeCard = forwardRef<SwipeCardHandle, SwipeCardProps>(function SwipeCard({
  event,
  laneLabel,
  laneColor,
  barLabel,
  score,
  scoreLabel,
  waveform,
  waveformAvailable,
  range,
  position,
  busy,
  onDecision,
  onDragState,
}, ref) {
  const cardRef = useRef<HTMLElement | null>(null);
  const gestureRef = useRef<Gesture | null>(null);
  const pendingOffsetRef = useRef(0);
  const dragWidthRef = useRef(0);
  const frameRef = useRef<number | null>(null);
  const commitTimerRef = useRef<number | null>(null);
  const committedRef = useRef(false);
  const draggingRef = useRef(false);
  const onDecisionRef = useRef(onDecision);
  const onDragStateRef = useRef(onDragState);
  const wasBusyRef = useRef(busy);
  const waveformId = useId();
  const [phase, setPhase] = useState<MotionPhase>('idle');
  const [offset, setOffset] = useState(0);
  const [cardWidth, setCardWidth] = useState(0);

  onDecisionRef.current = onDecision;
  onDragStateRef.current = onDragState;

  const notifyDragging = useCallback((next: boolean) => {
    if (draggingRef.current === next) return;
    draggingRef.current = next;
    onDragStateRef.current?.(next);
  }, []);

  const cancelFrame = useCallback(() => {
    if (frameRef.current === null) return;
    window.cancelAnimationFrame(frameRef.current);
    frameRef.current = null;
  }, []);

  const setOffsetNow = useCallback((next: number) => {
    cancelFrame();
    pendingOffsetRef.current = next;
    setOffset(next);
  }, [cancelFrame]);

  const queueOffset = useCallback((next: number) => {
    pendingOffsetRef.current = next;
    if (frameRef.current !== null) return;
    frameRef.current = window.requestAnimationFrame(() => {
      frameRef.current = null;
      setOffset(pendingOffsetRef.current);
    });
  }, []);

  const releaseCapture = useCallback((pointerId: number) => {
    const card = cardRef.current;
    if (!card?.hasPointerCapture(pointerId)) return;
    try {
      card.releasePointerCapture(pointerId);
    } catch {
      // The browser may already have released capture after cancellation.
    }
  }, []);

  const abandonGesture = useCallback((resetPosition = true, keepMotion = false) => {
    const active = gestureRef.current;
    gestureRef.current = null;
    if (active) releaseCapture(active.pointerId);
    if (!keepMotion) notifyDragging(false);
    if (resetPosition) {
      setPhase('idle');
      setOffsetNow(0);
    }
  }, [notifyDragging, releaseCapture, setOffsetNow]);

  const decide = useCallback((decision: SwipeDecision) => {
    if (busy || committedRef.current) return;
    committedRef.current = true;
    abandonGesture(false, true);
    notifyDragging(true);

    const reducedMotion = typeof window !== 'undefined'
      && typeof window.matchMedia === 'function'
      && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reducedMotion) {
      setPhase('idle');
      setOffsetNow(0);
      try {
        onDecisionRef.current(decision);
      } finally {
        notifyDragging(false);
      }
      return;
    }

    const direction = decision === 'accept' ? 1 : -1;
    const flyDistance = Math.max(dragWidthRef.current * 1.5, window.innerWidth * 1.15);
    setPhase('exit');
    setOffsetNow(direction * flyDistance);
    commitTimerRef.current = window.setTimeout(() => {
      commitTimerRef.current = null;
      try {
        onDecisionRef.current(decision);
      } finally {
        notifyDragging(false);
      }
    }, COMMIT_ANIMATION_MS);
  }, [abandonGesture, busy, notifyDragging, setOffsetNow]);

  useImperativeHandle(ref, () => ({ decide }), [decide]);

  const waveformBars = useMemo(() => reduceWaveform(waveform), [waveform]);
  const waveformPeak = Math.max(0, ...waveformBars.map((value) => Number.isFinite(value) ? Math.abs(value) : 0));
  const normalizedScore = score !== null && Number.isFinite(score) ? clamp(score, 0, 1) : null;
  const rangeDuration = range.end - range.start;
  const hitPosition = rangeDuration > 0
    ? clamp((event.timestamp - range.start) / rangeDuration, 0, 1) * 100
    : 50;
  const playheadPosition = rangeDuration > 0 && Number.isFinite(position)
    ? clamp((position - range.start) / rangeDuration, 0, 1) * 100
    : 0;
  const playheadVisible = rangeDuration > 0 && Number.isFinite(position)
    && position >= range.start && position <= range.end;
  const tilt = phase === 'dragging' ? clamp(offset / 32, -7, 7) : 0;
  const accessibleName = laneLabel + ' ' + displayEventType(event.event_type) + ', ' + barLabel + ', ' + formatTimestamp(event.timestamp);
  const stampUnit = Math.max(1, (cardWidth || 360) * 0.24);
  const cardStyle = {
    '--swipe-x': offset + 'px',
    '--swipe-tilt': tilt + 'deg',
    '--lane-color': laneColor,
    '--keep-opacity': clamp(offset / stampUnit, 0, 1),
    '--reject-opacity': clamp(-offset / stampUnit, 0, 1),
  } as CSSProperties;

  const handlePointerDown = (pointerEvent: ReactPointerEvent<HTMLElement>) => {
    if (busy || committedRef.current || !pointerEvent.isPrimary) return;
    if (pointerEvent.pointerType === 'mouse' && pointerEvent.button !== 0) return;
    const width = Math.max(1, pointerEvent.currentTarget.getBoundingClientRect().width);
    dragWidthRef.current = width;
    setCardWidth(width);
    gestureRef.current = {
      pointerId: pointerEvent.pointerId,
      startX: pointerEvent.clientX,
      startY: pointerEvent.clientY,
      width,
      axis: 'pending',
    };
    try {
      pointerEvent.currentTarget.setPointerCapture(pointerEvent.pointerId);
    } catch {
      // Pointer capture is optional on older browser surfaces.
    }
  };

  const handlePointerMove = (pointerEvent: ReactPointerEvent<HTMLElement>) => {
    const gesture = gestureRef.current;
    if (!gesture || gesture.pointerId !== pointerEvent.pointerId) return;
    const deltaX = pointerEvent.clientX - gesture.startX;
    const deltaY = pointerEvent.clientY - gesture.startY;
    if (gesture.axis === 'pending') {
      if (Math.abs(deltaY) > AXIS_LOCK_DISTANCE && Math.abs(deltaY) > Math.abs(deltaX) * 1.15) {
        abandonGesture();
        return;
      }
      if (Math.abs(deltaX) <= AXIS_LOCK_DISTANCE || Math.abs(deltaX) <= Math.abs(deltaY)) return;
      gesture.axis = 'horizontal';
      setPhase('dragging');
      notifyDragging(true);
    }
    queueOffset(deltaX);
  };

  const handlePointerUp = (pointerEvent: ReactPointerEvent<HTMLElement>) => {
    const gesture = gestureRef.current;
    if (!gesture || gesture.pointerId !== pointerEvent.pointerId) return;
    const deltaX = pointerEvent.clientX - gesture.startX;
    const movedHorizontally = gesture.axis === 'horizontal';
    gestureRef.current = null;
    releaseCapture(pointerEvent.pointerId);
    if (movedHorizontally && Math.abs(deltaX) >= gesture.width * SWIPE_THRESHOLD) {
      decide(deltaX > 0 ? 'accept' : 'reject');
      return;
    }
    notifyDragging(false);
    setPhase('idle');
    setOffsetNow(0);
  };

  const handlePointerCancel = (pointerEvent: ReactPointerEvent<HTMLElement>) => {
    if (gestureRef.current?.pointerId === pointerEvent.pointerId) abandonGesture();
  };

  const handleLostPointerCapture = (pointerEvent: ReactPointerEvent<HTMLElement>) => {
    if (gestureRef.current?.pointerId === pointerEvent.pointerId) abandonGesture();
  };

  useEffect(() => {
    const wasBusy = wasBusyRef.current;
    wasBusyRef.current = busy;
    if (busy && gestureRef.current) abandonGesture();
    if (wasBusy && !busy && committedRef.current) {
      committedRef.current = false;
      setPhase('idle');
      setOffsetNow(0);
    }
  }, [abandonGesture, busy, setOffsetNow]);

  useEffect(() => () => {
    cancelFrame();
    if (commitTimerRef.current !== null) window.clearTimeout(commitTimerRef.current);
    commitTimerRef.current = null;
    const active = gestureRef.current;
    if (active) releaseCapture(active.pointerId);
    gestureRef.current = null;
    if (draggingRef.current) {
      draggingRef.current = false;
      onDragStateRef.current?.(false);
    }
  }, [cancelFrame, releaseCapture]);

  return (
    <div className="swipe-card-stack">
      <article ref={cardRef} data-event-id={event.id} className={'swipe-card swipe-card--' + phase}
        style={cardStyle} tabIndex={0} role="group" aria-roledescription="swipe review card"
        aria-label={accessibleName} aria-describedby={waveformId + '-instructions'} aria-disabled={busy}
        onPointerDown={handlePointerDown} onPointerMove={handlePointerMove} onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerCancel} onLostPointerCapture={handleLostPointerCapture}>
        <span className="swipe-card__stamp swipe-card__stamp--keep" aria-hidden="true">KEEP</span>
        <span className="swipe-card__stamp swipe-card__stamp--reject" aria-hidden="true">REMOVE</span>
        <header className="swipe-card__header">
          <span className="swipe-card__lane"><i aria-hidden="true" />{laneLabel}</span>
          <span className="swipe-card__bar">{barLabel}</span>
        </header>
        <div className="swipe-card__event">
          <div className="swipe-card__event-title">
            <h2>{displayEventType(event.event_type)}</h2>
            <time dateTime={'PT' + Math.max(0, event.timestamp).toFixed(2) + 'S'}>{formatTimestamp(event.timestamp)}</time>
          </div>
          <p className="swipe-card__event-caption">Detected drum hit</p>
        </div>
        <div className="swipe-card__waveform-block">
          <div className="swipe-card__waveform-label">
            <span>{waveformAvailable ? 'Recorded drum stem waveform' : 'Drum stem waveform unavailable'}</span>
            <span>{formatTimestamp(range.start)}–{formatTimestamp(range.end)}</span>
          </div>
          <div className="swipe-card__waveform" role="img"
            aria-label={(waveformAvailable ? 'Recorded drum stem waveform. ' : 'Drum stem waveform unavailable. ')
              + 'Detected hit at ' + formatTimestamp(event.timestamp)
              + (playheadVisible ? '; playhead at ' + formatTimestamp(position) : '')}>
            <div className="swipe-card__waveform-bars" aria-hidden="true">
              {waveformBars.map((value, index) => {
                const amplitude = Number.isFinite(value) ? Math.abs(value) : 0;
                const relative = waveformPeak > 0 ? amplitude / waveformPeak : 0;
                const height = waveformPeak > 0 ? 6 + relative * 88 : 5;
                return <span className="swipe-card__waveform-bar" key={index} style={{ height: height + '%' }} />;
              })}
            </div>
            <span className="swipe-card__hit-marker" style={{ left: hitPosition + '%' }} aria-hidden="true" />
            {playheadVisible && <span className="swipe-card__playhead"
              style={{ '--playhead-position': playheadPosition + '%' } as CSSProperties} aria-hidden="true" />}
            <span className="swipe-card__waveform-center" aria-hidden="true" />
          </div>
          <span id={waveformId + '-instructions'} className="swipe-card__instructions">
            Drag right to keep or left to reject. Vertical movement scrolls the page.
          </span>
        </div>
        <footer className="swipe-card__confidence">
          <div className="swipe-card__confidence-label">
            <span>{scoreLabel || 'Detection score'}</span>
            <strong>{normalizedScore === null ? 'Not scored' : Math.round(normalizedScore * 100) + '%'}</strong>
          </div>
          <div className="swipe-card__confidence-track" role="img"
            aria-label={normalizedScore === null
              ? (scoreLabel || 'Detection score') + ' not provided'
              : (scoreLabel || 'Detection score') + ' ' + Math.round(normalizedScore * 100) + ' percent'}>
            {normalizedScore !== null && <span style={{ width: normalizedScore * 100 + '%' }} />}
          </div>
        </footer>
      </article>
    </div>
  );
});
