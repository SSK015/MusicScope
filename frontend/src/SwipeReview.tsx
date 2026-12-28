import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, Check, ChevronDown, Loader2, Pause, Play, SkipForward, SlidersHorizontal, Undo2, X } from 'lucide-react';
import { ApiError, apiErrorMessage, requestJson } from './types';
import type { AnalysisResult, EventItem } from './types';
import type { useAudioEngine } from './useAudioEngine';
import { classifyDrumEvent } from './timelineHelpers';
import { beatWindow, buildPatternGrid, patternPosition } from './patternGrid.ts';
import type { PatternFilter } from './patternGrid.ts';
import { buildSwipeQueue, canRestoreSwipe, completeSwipeUndo, drumLaneMeta, peekSwipeUndo, rememberSwipe, statusDecision, swipeLaneCounts } from './swipeReview.ts';
import type { SwipeLane, SwipeUndo } from './swipeReview.ts';
import { reviewProgress, reviewScore, reviewStatus } from './reviewWorkflow.ts';
import { PatternGrid } from './PatternGrid.tsx';
import { SwipeCard } from './SwipeCard.tsx';
import type { SwipeCardHandle } from './SwipeCard.tsx';
import './swipeReview.css';

type Audio = ReturnType<typeof useAudioEngine>;
type Props = {
  result: AnalysisResult;
  audio: Audio;
  threshold: number;
  onThreshold: (value: number) => void;
  onResult: (result: AnalysisResult) => void;
  onReload: () => Promise<void>;
  onExit: (hit: { id: string | null; timestamp: number }) => void;
  onBusy: (busy: boolean) => void;
  initialEventId: string | null;
  suspended: boolean;
};
type Preferences = { currentId: string | null; source: 'original' | 'drums'; lane: SwipeLane };

function readPreferences(jobId: string): Preferences {
  try {
    const value = JSON.parse(localStorage.getItem('musicscope:swipe:' + jobId) ?? '{}');
    const lane: SwipeLane = ['all', 'kick', 'snare', 'hi_hat', 'other', 'unknown'].includes(value.lane) ? value.lane : 'all';
    return {
      currentId: typeof value.currentId === 'string' ? value.currentId : null,
      source: value.source === 'original' ? 'original' : 'drums',
      lane,
    };
  } catch {
    return { currentId: null, source: 'drums', lane: 'all' };
  }
}

export function SwipeReview({ result, audio, threshold, onThreshold, onResult, onReload, onExit, onBusy, initialEventId, suspended }: Props) {
  const [preferences] = useState(() => readPreferences(result.id));
  const [currentId, setCurrentId] = useState<string | null>(initialEventId ?? preferences.currentId);
  const [lane, setLane] = useState<SwipeLane>(preferences.lane);
  const [stepFilter, setStepFilter] = useState<PatternFilter | null>(null);
  const [skipped, setSkipped] = useState<Set<string>>(() => new Set());
  const [source, setSource] = useState<'original' | 'drums'>(preferences.source);
  const [history, setHistory] = useState<SwipeUndo[]>([]);
  const [busy, setBusy] = useState(false);
  const [moving, setMoving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState('Decisions save automatically.');
  const [waveform, setWaveform] = useState<number[]>([]);
  const [waveformLoading, setWaveformLoading] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const card = useRef<SwipeCardHandle>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const busyRef = useRef(false);
  const movingRef = useRef(false);
  const revision = useRef(result.revision);
  const latest = useRef({ result, audio, onResult, onReload, onExit, onBusy });
  latest.current = { result, audio, onResult, onReload, onExit, onBusy };

  const drumEvents = useMemo(() => result.events.filter((event) => event.instrument === 'drums'), [result.events]);
  const model = useMemo(() => buildPatternGrid(result), [result.events, result.beats, result.downbeats, result.grid, result.bpm, result.duration]);
  const allQueue = useMemo(() => buildSwipeQueue(drumEvents, threshold), [drumEvents, threshold]);
  const counts = useMemo(() => swipeLaneCounts(allQueue), [allQueue]);
  const queue = useMemo(() => buildSwipeQueue(drumEvents, threshold, {
    lane,
    step: stepFilter,
    positions: model.hits,
    skipped,
  }), [drumEvents, threshold, lane, stepFilter, model.hits, skipped]);
  const current = queue.find((event) => event.id === currentId) ?? queue[0] ?? null;
  const stats = useMemo(() => reviewProgress(drumEvents, threshold), [drumEvents, threshold]);
  const hasDrumStem = result.tracks.some((track) => track.instrument === 'drums' && track.available);
  const effectiveSource = source === 'drums' && hasDrumStem ? 'drums' : 'original';
  const range = useMemo(() => beatWindow(result, current?.timestamp ?? 0),
    [result.beats, result.bpm, result.duration, current?.timestamp]);
  const location = current ? patternPosition(model, current.timestamp) : patternPosition(model, audio.position);
  const barLabel = location
    ? (location.bar >= 0 ? 'Bar ' + (location.bar + 1) : 'Pickup') + (model.provisional ? ' · provisional' : '')
    : 'Bar unavailable';
  const currentLane = current ? classifyDrumEvent(current.event_type) : 'unknown';
  const laneMeta = drumLaneMeta(currentLane);
  const score = current ? reviewScore(current) : null;
  const locked = busy || moving;
  const remainingSkipped = allQueue.filter((event) => skipped.has(event.id)).length;
  const finished = stats.total > 0 && stats.remaining === 0;
  const lastHit = useRef({ id: initialEventId, timestamp: audio.position });
  if (current) lastHit.current = { id: current.id, timestamp: current.timestamp };

  useEffect(() => {
    if (result.revision !== revision.current) {
      revision.current = result.revision;
      setHistory([]);
      setNotice('Analysis changed outside this review. Undo history was cleared.');
    }
  }, [result.revision]);

  useEffect(() => {
    try {
      localStorage.setItem('musicscope:swipe:' + result.id, JSON.stringify({
        currentId: current?.id ?? currentId,
        lane,
        source,
      }));
    } catch {
      // Review remains usable when browser storage is disabled.
    }
  }, [result.id, current?.id, currentId, lane, source]);

  useEffect(() => {
    if (suspended || locked || !current) {
      latest.current.audio.pause();
      return;
    }
    latest.current.audio.playSwipeLoop(range, effectiveSource);
  }, [current?.id, current?.timestamp, range.start, range.end, effectiveSource, suspended, locked]);

  useEffect(() => {
    let cancelled = false;
    setWaveform([]);
    if (!current || !hasDrumStem) {
      setWaveformLoading(false);
      return;
    }
    setWaveformLoading(true);
    latest.current.audio.getSwipeWaveform(range, 192)
      .then((peaks) => { if (!cancelled) setWaveform(peaks); })
      .catch(() => {
        if (cancelled) return;
        const peaks = result.tracks.find((track) => track.instrument === 'drums')?.peaks ?? [];
        const start = Math.floor(range.start / Math.max(result.duration, 1e-9) * peaks.length);
        const end = Math.max(start + 1, Math.ceil(range.end / Math.max(result.duration, 1e-9) * peaks.length));
        setWaveform(peaks.slice(start, end));
      })
      .finally(() => { if (!cancelled) setWaveformLoading(false); });
    return () => { cancelled = true; };
  }, [current?.id, range.start, range.end, hasDrumStem, result.id]);

  useEffect(() => {
    heading.current?.focus({ preventScroll: true });
    return () => {
      latest.current.audio.stopSwipeReview();
      latest.current.onBusy(false);
    };
  }, []);

  useEffect(() => { onBusy(locked); }, [locked, onBusy]);

  const setWorking = (value: boolean) => {
    busyRef.current = value;
    setBusy(value);
  };

  const saveResult = (updated: AnalysisResult) => {
    revision.current = updated.revision;
    latest.current.onResult(updated);
  };

  const postDecision = (value: AnalysisResult, decision: 'accept' | 'reject' | 'reset', ids: string[]) =>
    requestJson<AnalysisResult>('/api/jobs/' + encodeURIComponent(value.id) + '/review', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ revision: value.revision, decision, event_ids: ids }),
    });

  const handleFailure = async (caught: unknown) => {
    if (caught instanceof ApiError && caught.status === 409) {
      setHistory([]);
      try { await latest.current.onReload(); } catch { /* Keep the original conflict message visible. */ }
    }
    setError(apiErrorMessage(caught));
  };

  const entryFor = (kind: SwipeUndo['kind'], event: EventItem): SwipeUndo => ({
    kind,
    ids: [event.id],
    cardId: event.id,
    timestamp: event.timestamp,
    previousStatus: reviewStatus(event),
    threshold,
    lane,
    step: stepFilter,
  });

  const decide = async (decision: 'accept' | 'reject') => {
    if (!current || busyRef.current) return;
    setWorking(true);
    setError(null);
    audio.pause();
    const event = current;
    const entry = entryFor('decision', event);
    const index = queue.findIndex((hit) => hit.id === event.id);
    const next = queue[index + 1] ?? queue.find((hit) => hit.id !== event.id);
    try {
      const updated = await postDecision(result, decision, [event.id]);
      saveResult(updated);
      setHistory((previous) => rememberSwipe(previous, entry));
      setCurrentId(next?.id ?? null);
      const label = drumLaneMeta(classifyDrumEvent(event.event_type)).label;
      setNotice(label + (decision === 'accept' ? ' kept.' : ' rejected.'));
    } catch (caught) {
      await handleFailure(caught);
    } finally {
      setWorking(false);
    }
  };

  const skip = () => {
    if (!current || busyRef.current || movingRef.current) return;
    const event = current;
    setHistory((previous) => rememberSwipe(previous, entryFor('skip', event)));
    setSkipped((previous) => new Set([...previous, event.id]));
    const index = queue.findIndex((hit) => hit.id === event.id);
    setCurrentId((queue[index + 1] ?? queue.find((hit) => hit.id !== event.id))?.id ?? null);
    setNotice('Skipped. This hit stays unreviewed.');
  };

  const replay = () => {
    if (!current || busyRef.current || movingRef.current) return;
    setError(null);
    audio.playSwipeLoop(range, effectiveSource);
  };

  const undo = async () => {
    const entry = peekSwipeUndo(history);
    if (!entry || busyRef.current || movingRef.current) return;
    setWorking(true);
    setError(null);
    audio.pause();
    try {
      if (entry.kind !== 'skip') {
        if (!canRestoreSwipe(result.events, entry)) {
          throw new Error('This hit changed after the decision. Refresh the analysis before undoing it.');
        }
        const updated = await postDecision(result, statusDecision(entry.previousStatus), entry.ids);
        saveResult(updated);
      }
      setHistory((previous) => completeSwipeUndo(previous, entry));
      setSkipped((previous) => {
        const next = new Set(previous);
        for (const id of entry.ids) next.delete(id);
        return next;
      });
      onThreshold(entry.threshold);
      setLane(entry.lane);
      setStepFilter(entry.step as PatternFilter | null);
      setCurrentId(entry.cardId);
      lastHit.current = { id: entry.cardId, timestamp: entry.timestamp };
      setNotice('Previous action undone.');
    } catch (caught) {
      await handleFailure(caught);
    } finally {
      setWorking(false);
    }
  };

  const exit = () => {
    if (busyRef.current || movingRef.current) return;
    audio.stopSwipeReview();
    onExit(lastHit.current);
  };

  const chooseLane = (next: SwipeLane) => {
    if (locked) return;
    setLane(next);
    setStepFilter(null);
    setCurrentId(null);
  };

  const updateFilter = (filter: PatternFilter | null) => {
    if (locked) return;
    setStepFilter(filter);
    if (filter) setLane(filter.lane);
    setCurrentId(null);
  };

  const clearFilters = () => {
    setLane('all');
    setStepFilter(null);
    setCurrentId(null);
  };

  const actions = useRef({
    decide: (decision: 'accept' | 'reject') => card.current?.decide(decision),
    skip,
    undo,
    replay,
    exit,
    blocked: false,
  });
  actions.current = {
    decide: (decision) => card.current?.decide(decision),
    skip,
    undo,
    replay,
    exit,
    blocked: locked || suspended,
  };

  useEffect(() => {
    const keydown = (event: KeyboardEvent) => {
      const target = event.target instanceof Element ? event.target : null;
      if (actions.current.blocked || event.repeat || event.altKey) return;
      if (target?.closest('input, textarea, select, [contenteditable="true"], [data-swipe-shortcuts="off"]')) return;
      const key = event.key.toLowerCase();
      if (event.ctrlKey || event.metaKey) {
        if (key === 'z' && !event.shiftKey) { event.preventDefault(); void actions.current.undo(); }
        return;
      }
      if (key === 'escape') { event.preventDefault(); actions.current.exit(); }
      else if (key === 'k' || key === 'arrowright') { event.preventDefault(); actions.current.decide('accept'); }
      else if (key === 'x' || key === 'arrowleft') { event.preventDefault(); actions.current.decide('reject'); }
      else if (key === 'n' || key === 'arrowdown') { event.preventDefault(); actions.current.skip(); }
      else if (key === 'z') { event.preventDefault(); void actions.current.undo(); }
      else if (key === 'p' || event.code === 'Space') {
        if (event.code === 'Space' && target?.closest('button, a, summary')) return;
        event.preventDefault();
        actions.current.replay();
      }
    };
    document.addEventListener('keydown', keydown);
    return () => document.removeEventListener('keydown', keydown);
  }, []);

  const showOther = counts.other > 0;
  const showUnknown = counts.unknown > 0;

  return (
    <main className="swipe-review" aria-label="Swipe review">
      <header className="swipe-review-heading">
        <div className="swipe-title-group">
          <button className="button button-secondary swipe-back" disabled={locked} onClick={exit} aria-label="Back to song timeline">
            <ArrowLeft size={16} /><span>Timeline</span><kbd>Esc</kbd>
          </button>
          <h2 ref={heading} tabIndex={-1}>Check detected hits</h2>
        </div>
        <div className="swipe-progress" aria-label="Swipe review progress">
          <div className="swipe-progress-labels"><span><strong>{stats.reviewed}</strong> / {stats.total} reviewed</span><span>{stats.remaining} left</span></div>
          <progress max={stats.total || 1} value={stats.reviewed} />
        </div>
      </header>

      <div className="swipe-review-toolbar">
        <nav className="swipe-lane-filters" aria-label="Filter by drum lane">
          <button className="swipe-lane-filter" aria-pressed={lane === 'all'} disabled={locked} onClick={() => chooseLane('all')}>
            All <strong>{allQueue.length}</strong>
          </button>
          {(['kick', 'snare', 'hi_hat'] as const).map((key) => {
            const meta = drumLaneMeta(key);
            return <button key={key} className="swipe-lane-filter" style={{ '--lane-color': meta.color } as React.CSSProperties}
              aria-pressed={lane === key} disabled={locked} onClick={() => chooseLane(key)}>
              <i aria-hidden="true" />{meta.label}<strong>{counts[key]}</strong>
            </button>;
          })}
          {showOther && <button className="swipe-lane-filter" style={{ '--lane-color': drumLaneMeta('other').color } as React.CSSProperties}
            aria-pressed={lane === 'other'} disabled={locked} onClick={() => chooseLane('other')}>
            <i aria-hidden="true" />Other<strong>{counts.other}</strong>
          </button>}
          {showUnknown && <button className="swipe-lane-filter" style={{ '--lane-color': drumLaneMeta('unknown').color } as React.CSSProperties}
            aria-pressed={lane === 'unknown'} disabled={locked} onClick={() => chooseLane('unknown')}>
            <i aria-hidden="true" />Other<strong>{counts.unknown}</strong>
          </button>}
          {stepFilter && <button className="swipe-step-filter" disabled={locked} onClick={() => setStepFilter(null)}>
            Step {stepFilter.step + 1}<X size={13} /><span className="visually-hidden">Clear step filter</span>
          </button>}
        </nav>
        <details className="swipe-review-settings">
          <summary><SlidersHorizontal size={14} /><span>Score cutoff</span><strong>{Math.round(threshold * 100)}%</strong><ChevronDown size={13} /></summary>
          <div className="swipe-threshold-panel">
            <label htmlFor="swipe-threshold">Review hits below <output>{Math.round(threshold * 100)}%</output></label>
            <input id="swipe-threshold" type="range" min="0" max="1" step=".01" value={threshold}
              disabled={locked} onChange={(event) => onThreshold(Number(event.target.value))} />
            <small>Only unreviewed drum hits enter the queue.</small>
          </div>
        </details>
      </div>

      {(error || audio.error) && <div className="swipe-error" role="alert">
        <span>{error ?? audio.error}</span>
        <button className="button button-secondary" disabled={!current || locked} onClick={replay}>Replay</button>
      </div>}

      <div className="swipe-review-layout">
        <section className="swipe-card-column" aria-label="Current hit review">
          {current ? (
            <>
              <div className="swipe-audio-controls">
                <span className="swipe-audio-state" role="status">
                  {waveformLoading ? 'Preparing waveform…' : audio.buffering ? 'Buffering audio…' : audio.playing ? 'Listening to the recording' : 'Recording paused'}
                </span>
                <div className="swipe-audio-actions">
                  <div className="mode-switch" role="group" aria-label="Review audio source">
                    <button aria-pressed={effectiveSource === 'drums'} disabled={locked || !hasDrumStem}
                      title={!hasDrumStem ? 'Drum stem unavailable' : 'Listen to separated drums'}
                      onClick={() => setSource('drums')}>Drums</button>
                    <button aria-pressed={effectiveSource === 'original'} disabled={locked}
                      onClick={() => setSource('original')}>Full mix</button>
                  </div>
                  <button className="icon-button swipe-replay-button" aria-label={audio.playing ? 'Pause review audio' : 'Replay hit'}
                    title={audio.playing ? 'Pause' : 'Replay'} disabled={locked || audio.buffering}
                    onClick={() => audio.playing ? audio.pause() : replay()}>
                    {audio.buffering ? <Loader2 size={16} className="spin" /> : audio.playing ? <Pause size={16} /> : <Play size={16} />}
                  </button>
                </div>
              </div>
              <SwipeCard key={current.id} ref={card} event={current} laneLabel={laneMeta.label} laneColor={laneMeta.color}
                barLabel={barLabel} score={score}
                scoreLabel={current.confidence == null && score != null ? 'Original model score' : 'Model score'}
                waveform={waveform} waveformAvailable={hasDrumStem} range={range} position={audio.position} busy={busy}
                onDecision={(decision) => void decide(decision)} onDragState={(value) => { movingRef.current = value; setMoving(value); }} />
              <div className="swipe-decision-actions" role="group" aria-label="Review decision">
                <button className="button button-secondary swipe-reject" disabled={locked} onClick={() => card.current?.decide('reject')}>
                  <X size={17} /><span>Reject</span><kbd>X / ←</kbd>
                </button>
                <button className="button button-secondary swipe-skip" disabled={locked} onClick={skip}>
                  <SkipForward size={16} /><span>Not sure</span><kbd>N / ↓</kbd>
                </button>
                <button className="button button-primary swipe-keep" disabled={locked} onClick={() => card.current?.decide('accept')}>
                  <Check size={17} /><span>Keep</span><kbd>K / →</kbd>
                </button>
              </div>
              <div className="swipe-secondary-actions">
                <button className="button button-secondary" disabled={locked || !history.length} onClick={() => void undo()}>
                  <Undo2 size={15} /><span>Undo</span><kbd>Z</kbd>
                </button>
                {stepFilter && <button className="button button-secondary" disabled={locked} onClick={clearFilters}>Clear filters</button>}
                <button className="swipe-help-toggle" type="button" aria-expanded={helpOpen} onClick={() => setHelpOpen((value) => !value)}>
                  Shortcuts <ChevronDown size={13} />
                </button>
              </div>
              {helpOpen && <div className="swipe-shortcuts" aria-label="Keyboard shortcuts">
                <span><kbd>K / →</kbd>Keep</span><span><kbd>X / ←</kbd>Reject</span><span><kbd>N / ↓</kbd>Skip</span>
                <span><kbd>Z / Ctrl+Z</kbd>Undo</span><span><kbd>Space / P</kbd>Replay</span><span><kbd>Esc</kbd>Timeline</span>
              </div>}
            </>
          ) : (
            <div className="swipe-empty" tabIndex={-1}>
              <span className="swipe-empty-orbit" aria-hidden="true"><Check size={23} /></span>
              <h3>{finished ? 'Review complete' : 'No hits in this queue'}</h3>
              <p>{finished ? 'All suggested drum hits have a decision.' : remainingSkipped ? remainingSkipped + ' skipped hit' + (remainingSkipped === 1 ? '' : 's') + ' can be reviewed later.' : 'Try another lane or adjust the score cutoff.'}</p>
              {remainingSkipped > 0 && <button className="button button-primary" onClick={() => { setSkipped(new Set()); setCurrentId(null); }}>
                Review skipped hits <strong>{remainingSkipped}</strong>
              </button>}
              {(lane !== 'all' || stepFilter) && <button className="button button-secondary" onClick={clearFilters}>Clear filters</button>}
            </div>
          )}
          <p className="swipe-status" role="status" aria-live="polite">{busy ? 'Saving review…' : notice}</p>
        </section>

        <aside className="swipe-pattern-column" aria-label="Rhythm context">
          <PatternGrid model={model} currentEventId={current?.id ?? null} position={audio.position} filter={stepFilter} onFilter={updateFilter} />
          <p className="swipe-context-note">Patterns summarize this song; they do not decide whether a hit is correct.</p>
        </aside>
      </div>
    </main>
  );
}
