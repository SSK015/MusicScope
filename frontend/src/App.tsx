import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ChangeEvent, DragEvent } from 'react';
import { AlertCircle, ChevronDown, Download, Flag, FolderOpen, Info, ListChecks, Loader2, Pause, Play, Plus, RefreshCw, Repeat2, SkipBack, Upload, Waves, X } from 'lucide-react';
import { ApiError, apiErrorMessage, requestJson, withBasePath } from './types';
import type { AnalysisResult, EventItem, Health, Job } from './types';
import { useAudioEngine } from './useAudioEngine';
import { formatTime, ReviewTimeline, TRACKS } from './TimelineReview';
import { EventInspector } from './EventInspector';
import type { EventForm } from './EventInspector';
import { SwipeReview } from './SwipeReview.tsx';

const Timeline = memo(ReviewTimeline);

const STATUS_LABELS: Record<Job['status'], string> = {
  queued: 'Queued',
  running: 'Processing',
  complete: 'Complete',
  failed: 'Failed',
};

type UploadSettings = {
  device: 'auto' | 'cpu' | 'cuda';
  separator: string;
  drumBackend: string;
};

function formatDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return 'Unknown time';
  return new Intl.DateTimeFormat('en-US', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' }).format(date);
}

function makeEventForm(event: EventItem): EventForm {
  return {
    instrument: event.instrument,
    timestamp: String(event.timestamp),
    duration: String(event.duration),
    eventType: event.event_type,
    bar: event.beat_position?.bar == null ? '' : String(event.beat_position.bar),
    beat: event.beat_position?.beat == null ? '' : String(event.beat_position.beat),
    subdivision: event.beat_position?.subdivision == null ? '' : String(event.beat_position.subdivision),
  };
}

function defaultNewForm(position: number, instrument: EventForm['instrument'] = 'drums', duration = .15): EventForm {
  return {
    instrument,
    timestamp: position.toFixed(3),
    duration: duration.toFixed(3),
    eventType: instrument === 'drums' ? 'kick' : 'activity',
    bar: '',
    beat: '',
    subdivision: '',
  };
}

function eventBeatPosition(form: EventForm) {
  if (!form.bar && !form.beat && !form.subdivision) return null;
  const numeric = (value: string) => value === '' ? null : Number(value);
  return { bar: numeric(form.bar), beat: numeric(form.beat), subdivision: numeric(form.subdivision) };
}

function responseDetail(status: number, statusText: string, body: string): ApiError {
  let detail = `${status} ${statusText}`.trim();
  try {
    const payload = JSON.parse(body) as { detail?: unknown; message?: unknown };
    const value = payload.detail ?? payload.message;
    if (typeof value === 'string') detail = value;
    else if (value != null) detail = JSON.stringify(value) ?? String(value);
  } catch {
    if (body) detail = body.slice(0, 500);
  }
  return new ApiError(status, detail);
}

function uploadJob(file: File, settings: UploadSettings, onProgress: (progress: number) => void): Promise<Job> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append('file', file);
    form.append('device', settings.device);
    form.append('separator', settings.separator);
    form.append('drum_backend', settings.drumBackend);
    const xhr = new XMLHttpRequest();
    xhr.open('POST', withBasePath('/api/jobs'));
    xhr.responseType = 'text';
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)));
    };
    xhr.onerror = () => reject(new Error('Could not connect to the local analysis service. Make sure the MusicScope service is running.'));
    xhr.onabort = () => reject(new Error('Upload cancelled.'));
    xhr.onload = () => {
      if (xhr.status < 200 || xhr.status >= 300) {
        reject(responseDetail(xhr.status, xhr.statusText, xhr.responseText));
        return;
      }
      try {
        resolve(JSON.parse(xhr.responseText) as Job);
      } catch {
        reject(new Error('The service returned unrecognized job data.'));
      }
    };
    xhr.send(form);
  });
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(() => {
    const requested = new URLSearchParams(window.location.search).get('job');
    return requested && /^[a-f0-9]{32}$/.test(requested) ? requested : null;
  });
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [loadingResult, setLoadingResult] = useState(false);
  const [pageError, setPageError] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploading, setUploading] = useState<{ filename: string; progress: number } | null>(null);
  const [settings, setSettings] = useState<UploadSettings>({ device: 'auto', separator: 'htdemucs', drumBackend: 'cnn' });
  const [selectedEventId, setSelectedEventId] = useState<string | null>(null);
  const [isNewEvent, setIsNewEvent] = useState(false);
  const [eventForm, setEventForm] = useState<EventForm>(() => defaultNewForm(0));
  const [eventSaving, setEventSaving] = useState(false);
  const [eventStatus, setEventStatus] = useState<string | null>(null);
  const [gridSaving, setGridSaving] = useState(false);
  const [tempoMultiplier, setTempoMultiplier] = useState(1);
  const [meterChoice, setMeterChoice] = useState('');
  const [anchorIndex, setAnchorIndex] = useState<number | null>(null);
  const [settingBar, setSettingBar] = useState(false);
  const [hitGroup, setHitGroup] = useState<EventItem[] | null>(null);
  const [guideOpen, setGuideOpen] = useState(false);
  const [tempoMenuOpen, setTempoMenuOpen] = useState(false);
  const [swipeOpen, setSwipeOpen] = useState(() => new URLSearchParams(window.location.search).get('view') === 'swipe');
  const [swipeSaving, setSwipeSaving] = useState(false);
  const [swipeInitialEventId, setSwipeInitialEventId] = useState<string | null>(null);
  const [reviewThreshold, setReviewThreshold] = useState(.6);
  const [timelineReveal, setTimelineReveal] = useState<{ timestamp: number; token: number } | null>(null);
  const previousReviewJob = useRef(selectedJobId);
  const swipeLaunchRef = useRef<HTMLButtonElement>(null);
  const [menu, setMenu] = useState<'library' | 'about' | 'export' | null>(null);
  const headerActionsRef = useRef<HTMLDivElement>(null);
  const tempoMenuRef = useRef<HTMLDivElement>(null);
  const [dragging, setDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const uploadSettingsRef = useRef(settings);
  const viewerAutoSelectRef = useRef(false);
  uploadSettingsRef.current = settings;

  const selectedJob = useMemo(() => jobs.find((job) => job.id === selectedJobId) ?? null, [jobs, selectedJobId]);
  const isViewer = health?.mode === 'viewer' || health?.inference_enabled === false;
  const audio = useAudioEngine({ jobId: selectedJobId, result });
  const selectedEvent = result?.events.find((event) => event.id === selectedEventId) ?? null;
  const availableTracks = useMemo(() => TRACKS.filter(({ key }) =>
    result?.tracks.some((track) => track.instrument === key && track.available)), [result?.tracks]);

  const annotationSaving = eventSaving || gridSaving || swipeSaving;
  const hasDrumEvents = useMemo(() => result?.events.some((event) => event.instrument === 'drums') ?? false, [result?.events]);
  const hasActiveJobs = jobs.some((job) => job.status === 'queued' || job.status === 'running');
  const timelineLoop = useMemo(() => !swipeOpen && audio.loopEnabled ? { start: audio.loopStart, end: audio.loopEnd } : null,
    [audio.loopEnabled, audio.loopStart, audio.loopEnd, swipeOpen]);
  const pickGridAnchor = useCallback((index: number) => {
    if (!gridSaving && result) {
      setAnchorIndex(index);
      audio.seek(result.beats[index]);
    }
  }, [audio.seek, gridSaving, result]);

  useEffect(() => {
    if (previousReviewJob.current !== selectedJobId) {
      previousReviewJob.current = selectedJobId;
      setSwipeOpen(false);
      setSwipeSaving(false);
      setSwipeInitialEventId(null);
      setTimelineReveal(null);
    }
    if (selectedJobId) {
      try {
        const saved = localStorage.getItem('musicscope:review:' + selectedJobId);
        const threshold = saved ? JSON.parse(saved).threshold : null;
        setReviewThreshold(typeof threshold === 'number' && threshold >= 0 && threshold <= 1 ? threshold : .6);
      } catch { setReviewThreshold(.6); }
    }
  }, [selectedJobId]);

  const changeReviewThreshold = useCallback((threshold: number) => {
    setReviewThreshold(threshold);
    if (selectedJobId) {
      try { localStorage.setItem('musicscope:review:' + selectedJobId, JSON.stringify({ threshold })); } catch {}
    }
  }, [selectedJobId]);

  const applyReviewResult = useCallback((updated: AnalysisResult) => {
    setResult((current) => current?.id === updated.id && current.revision <= updated.revision ? updated : current);
  }, []);

  useEffect(() => {
    setTempoMultiplier(1);
  }, [result?.id]);

  useEffect(() => {
    if (!menu && !tempoMenuOpen && !guideOpen && !settingBar && !hitGroup) return;
    const outside = (event: PointerEvent) => {
      const target = event.target as Node;
      if (menu && !headerActionsRef.current?.contains(target)) setMenu(null);
      if (tempoMenuOpen && !tempoMenuRef.current?.contains(target)) setTempoMenuOpen(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      if (menu) setMenu(null);
      else if (tempoMenuOpen) setTempoMenuOpen(false);
      else if (guideOpen) setGuideOpen(false);
      else if (hitGroup) setHitGroup(null);
      else if (settingBar && !gridSaving) setSettingBar(false);
    };
    document.addEventListener('pointerdown', outside);
    document.addEventListener('keydown', escape);
    return () => {
      document.removeEventListener('pointerdown', outside);
      document.removeEventListener('keydown', escape);
    };
  }, [menu, tempoMenuOpen, guideOpen, settingBar, hitGroup, gridSaving]);

  useEffect(() => {
    const url = new URL(window.location.href);
    if (selectedJobId) url.searchParams.set('job', selectedJobId);
    else url.searchParams.delete('job');
    if (swipeOpen) url.searchParams.set('view', 'swipe');
    else url.searchParams.delete('view');
    window.history.replaceState(null, '', url);
  }, [selectedJobId, swipeOpen]);

  const refreshJobs = useCallback(async () => {
    try {
      const next = await requestJson<Job[]>('/api/jobs');
      setJobs(next.sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime()));
    } catch (error) {
      setPageError(`Could not retrieve the job list: ${apiErrorMessage(error)}`);
    }
  }, []);

  const refreshHealth = useCallback(async (signal?: AbortSignal) => {
    try {
      const nextHealth = await requestJson<Health>('/api/health', signal ? { signal } : undefined);
      setHealth(nextHealth);
      setSettings((current) => ({
        ...current,
        separator: nextHealth.capabilities.separators.includes(current.separator) ? current.separator : (nextHealth.capabilities.separators[0] ?? current.separator),
        drumBackend: nextHealth.capabilities.drum_backends.includes(current.drumBackend) ? current.drumBackend : (nextHealth.capabilities.drum_backends.includes('cnn') ? 'cnn' : (nextHealth.capabilities.drum_backends[0] ?? current.drumBackend)),
      }));
    } catch (error) {
      if (!signal?.aborted) setPageError(`Could not connect to the local service: ${apiErrorMessage(error)}`);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void refreshHealth(controller.signal);
    requestJson<Job[]>('/api/jobs', { signal: controller.signal }).then((next) => {
      if (!controller.signal.aborted) setJobs(next.sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime()));
    }).catch((error) => {
      if (!controller.signal.aborted) setPageError(`Could not retrieve the job list: ${apiErrorMessage(error)}`);
    });
    return () => controller.abort();
  }, [refreshHealth]);

  useEffect(() => {
    if (viewerAutoSelectRef.current || !health) return;
    const requestedJob = new URLSearchParams(window.location.search).get('job');
    if (requestedJob || selectedJobId) {
      viewerAutoSelectRef.current = true;
      return;
    }
    if (health.mode !== 'viewer' && health.inference_enabled !== false) {
      viewerAutoSelectRef.current = true;
      return;
    }
    if (jobs.length > 0) {
      setSelectedJobId(jobs[0].id);
      viewerAutoSelectRef.current = true;
    }
  }, [health, jobs, selectedJobId]);

  useEffect(() => {
    if (!hasActiveJobs) return;
    const timer = window.setInterval(() => { void refreshJobs(); }, 1800);
    return () => window.clearInterval(timer);
  }, [hasActiveJobs, refreshJobs]);

  useEffect(() => {
    setResult(null);
    setSelectedEventId(null);
    setIsNewEvent(false);
    setEventStatus(null);
    setSettingBar(false);
    setAnchorIndex(null);
    setHitGroup(null);
    if (!selectedJob || selectedJob.status !== 'complete') {
      setLoadingResult(false);
      return;
    }
    const controller = new AbortController();
    setLoadingResult(true);
    requestJson<AnalysisResult>(`/api/jobs/${encodeURIComponent(selectedJob.id)}/result`, { signal: controller.signal })
      .then((next) => { if (!controller.signal.aborted) setResult(next); })
      .catch((error) => { if (!controller.signal.aborted) setPageError(`Could not read the analysis result: ${apiErrorMessage(error)}`); })
      .finally(() => { if (!controller.signal.aborted) setLoadingResult(false); });
    return () => controller.abort();
  }, [selectedJob?.id, selectedJob?.status]);

  useEffect(() => {
    if (!result) return;
    setSelectedEventId((current) => current && result.events.some((event) => event.id === current) ? current : null);
  }, [result]);

  useEffect(() => {
    if (selectedEvent) {
      setEventForm(makeEventForm(selectedEvent));
      setIsNewEvent(false);
    }
  }, [selectedEvent?.id, selectedEvent?.timestamp, selectedEvent?.duration, selectedEvent?.event_type, selectedEvent?.verified, result?.revision]);

  const acceptFile = useCallback(async (file: File) => {
    if (isViewer) return;
    if (file.size > 200 * 1024 * 1024) {
      setUploadError('The file exceeds the 200 MB limit. Choose a smaller audio file.');
      return;
    }
    if (!/\.(wav|mp3|flac)$/i.test(file.name)) {
      setUploadError('Only MP3, WAV, and FLAC audio files are supported.');
      return;
    }
    setUploadError(null);
    setPageError(null);
    setUploading({ filename: file.name, progress: 0 });
    try {
      const job = await uploadJob(file, uploadSettingsRef.current, (progress) => setUploading({ filename: file.name, progress }));
      setJobs((current) => [job, ...current.filter((item) => item.id !== job.id)]);
      setSelectedJobId(job.id);
      void refreshJobs();
    } catch (error) {
      setUploadError(apiErrorMessage(error));
    } finally {
      setUploading(null);
    }
  }, [isViewer, refreshJobs]);

  const onFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) void acceptFile(file);
    event.target.value = '';
  };

  const onDrop = (event: DragEvent<HTMLElement>) => {
    event.preventDefault();
    setDragging(false);
    if (isViewer) return;
    const file = event.dataTransfer.files?.[0];
    if (file) void acceptFile(file);
  };

  const reloadResult = useCallback(async () => {
    if (!selectedJobId) return;
    setLoadingResult(true);
    try {
      setResult(await requestJson<AnalysisResult>(`/api/jobs/${encodeURIComponent(selectedJobId)}/result`));
      setPageError(null);
    } catch (error) {
      setPageError(`Failed to refresh the analysis result: ${apiErrorMessage(error)}`);
    } finally {
      setLoadingResult(false);
    }
  }, [selectedJobId]);

  const saveEvent = async (verified: boolean) => {
    if (!result || !selectedJobId) return;
    const timestamp = Number(eventForm.timestamp);
    const duration = Number(eventForm.duration);
    if (!Number.isFinite(timestamp) || !Number.isFinite(duration) || timestamp < 0 || duration < 0 || timestamp + duration > result.duration + 0.002) {
      setEventStatus(null);
      setPageError('Event time must fall within the song duration.');
      return;
    }
    setEventSaving(true);
    setPageError(null);
    try {
      let updated: AnalysisResult;
      if (isNewEvent) {
        updated = await requestJson<AnalysisResult>(`/api/jobs/${encodeURIComponent(selectedJobId)}/events`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ timestamp, duration, instrument: eventForm.instrument, event_type: eventForm.eventType, revision: result.revision }),
        });
      } else if (selectedEvent) {
        const patch: Record<string, unknown> = { timestamp, duration, event_type: eventForm.eventType, verified, revision: result.revision };
        const oldBeatPosition = selectedEvent.beat_position;
        const beatFieldsChanged = eventForm.bar !== (oldBeatPosition?.bar == null ? '' : String(oldBeatPosition.bar))
          || eventForm.beat !== (oldBeatPosition?.beat == null ? '' : String(oldBeatPosition.beat))
          || eventForm.subdivision !== (oldBeatPosition?.subdivision == null ? '' : String(oldBeatPosition.subdivision));
        if (beatFieldsChanged) patch.beat_position = eventBeatPosition(eventForm);
        updated = await requestJson<AnalysisResult>(`/api/jobs/${encodeURIComponent(selectedJobId)}/events/${encodeURIComponent(selectedEvent.id)}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(patch),
        });
      } else return;
      const priorEventIds = new Set(result.events.map((item) => item.id));
      setResult(updated);
      setEventStatus(isNewEvent ? 'Event added.' : verified ? 'Changes saved and verified.' : 'Changes saved as an unverified candidate.');
      if (isNewEvent) {
        const added = updated.events.find((item) => !priorEventIds.has(item.id));
        setSelectedEventId(added?.id ?? null);
        setIsNewEvent(false);
      }
    } catch (error) {
      if (error instanceof ApiError && error.status === 409) {
        await reloadResult();
        setPageError(apiErrorMessage(error));
      } else setPageError(apiErrorMessage(error));
    } finally {
      setEventSaving(false);
    }
  };

  const deleteEvent = async () => {
    if (!result || !selectedEvent || !selectedJobId) return;
    setEventSaving(true);
    setPageError(null);
    try {
      const updated = await requestJson<AnalysisResult>(`/api/jobs/${encodeURIComponent(selectedJobId)}/events/${encodeURIComponent(selectedEvent.id)}?revision=${result.revision}`, { method: 'DELETE' });
      setResult(updated);
      setSelectedEventId(null);
      setIsNewEvent(false);
      setEventStatus(null);
    } catch (error) {
      if (error instanceof ApiError && error.status === 409) {
        await reloadResult();
        setPageError(apiErrorMessage(error));
      } else setPageError(apiErrorMessage(error));
    } finally {
      setEventSaving(false);
    }
  };

  const applyGrid = async () => {
    if (!result || !selectedJobId || anchorIndex == null || !['3', '4'].includes(meterChoice)) return;
    setGridSaving(true);
    setPageError(null);
    try {
      const updated = await requestJson<AnalysisResult>(`/api/jobs/${encodeURIComponent(selectedJobId)}/grid`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ beats_per_bar: Number(meterChoice), first_downbeat_index: anchorIndex, revision: result.revision }),
      });
      setResult(updated);
      setSettingBar(false);
    } catch (error) {
      if (error instanceof ApiError && error.status === 409) {
        await reloadResult();
        setPageError(apiErrorMessage(error));
      } else setPageError(apiErrorMessage(error));
    } finally {
      setGridSaving(false);
    }
  };

  const startNewEvent = () => {
    if (!result || !availableTracks.length) return;
    const instrument = availableTracks.some(({ key }) => key === 'drums') ? 'drums' : availableTracks[0].key;
    const timestamp = Math.max(0, Math.min(Math.floor(audio.position * 1000), Math.ceil(result.duration * 1000) - 1) / 1000);
    setSettingBar(false);
    setHitGroup(null);
    setSelectedEventId(null);
    setIsNewEvent(true);
    setEventForm(defaultNewForm(timestamp, instrument, Math.min(.15, Math.floor(Math.max(0, result.duration - timestamp) * 1000) / 1000)));
    setEventStatus(null);
  };

  const closeInspector = useCallback(() => {
    setSelectedEventId(null);
    setIsNewEvent(false);
    setEventStatus(null);
  }, []);

  const selectEvent = useCallback((event: EventItem) => {
    if (annotationSaving) return;
    setHitGroup(null);
    setSettingBar(false);
    setSelectedEventId(event.id);
    setEventForm(makeEventForm(event));
    setIsNewEvent(false);
    setEventStatus(null);
    if (event.review_status === 'rejected') {
      audio.pause();
      audio.seek(event.timestamp);
    } else audio.auditionEvent(event);
  }, [annotationSaving, audio.auditionEvent, audio.pause, audio.seek]);

  const selectHitGroup = useCallback((events: EventItem[]) => {
    if (annotationSaving) return;
    closeInspector();
    setHitGroup(events);
  }, [annotationSaving, closeInspector]);

  const enterSwipe = useCallback(() => {
    if (!hasDrumEvents || annotationSaving) return;
    const initial = selectedEvent ? makeEventForm(selectedEvent) : null;
    if (isNewEvent || (initial && (Object.keys(initial) as Array<keyof EventForm>)
      .some((field) => initial[field] !== eventForm[field]))) {
      setPageError('Save or close your event edits before reviewing hits.');
      return;
    }
    audio.pause();
    audio.prepareSwipePlayback();
    setPageError(null);
    setMenu(null);
    setTempoMenuOpen(false);
    setGuideOpen(false);
    setHitGroup(null);
    setSettingBar(false);
    setSwipeInitialEventId(selectedEventId);
    closeInspector();
    setSwipeOpen(true);
  }, [annotationSaving, audio.pause, audio.prepareSwipePlayback, closeInspector, eventForm, hasDrumEvents, isNewEvent, selectedEvent, selectedEventId]);

  const exitSwipe = useCallback(({ timestamp }: { id: string | null; timestamp: number }) => {
    setSwipeOpen(false);
    setSwipeSaving(false);
    setTimelineReveal((current) => ({ timestamp, token: (current?.token ?? 0) + 1 }));
    audio.seek(timestamp);
    window.requestAnimationFrame(() => swipeLaunchRef.current?.focus({ preventScroll: true }));
  }, [audio.seek]);

  useEffect(() => {
    if (!result || swipeOpen || menu || tempoMenuOpen || guideOpen || settingBar || isNewEvent || annotationSaving) return;
    const handleKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
      const target = event.target instanceof Element ? event.target : null;
      if (target?.closest('input, select, textarea, [contenteditable="true"]')) return;
      if (event.key.toLowerCase() === 'r' && hasDrumEvents) {
        event.preventDefault();
        enterSwipe();
      } else if (event.code === 'Space' && !target?.closest('button, summary, a')) {
        event.preventDefault();
        audio.togglePlayback();
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [annotationSaving, audio.togglePlayback, enterSwipe, guideOpen, hasDrumEvents, isNewEvent, menu, result, settingBar, swipeOpen, tempoMenuOpen]);

  const startGrid = () => {
    if (!result) return;
    closeInspector();
    setHitGroup(null);
    setAnchorIndex(null);
    setMeterChoice(result.grid.beats_per_bar == null ? '' : String(result.grid.beats_per_bar));
    setSettingBar(true);
  };

  const exportResult = async (format: 'json' | 'csv') => {
    setMenu(null);
    if (!selectedJobId || !result) return;
    try {
      const response = await fetch(withBasePath(`/api/jobs/${encodeURIComponent(selectedJobId)}/export?format=${format}`));
      if (!response.ok) throw responseDetail(response.status, response.statusText, await response.text());
      const blob = await response.blob();
      const objectUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      const baseName = result.filename.replace(/\.[^/.]+$/, '').replace(/[\\/:*?"<>|]/g, '_');
      link.href = objectUrl;
      link.download = `${baseName}-musicscope.${format}`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(objectUrl);
    } catch (error) {
      setPageError(`Export failed: ${apiErrorMessage(error)}`);
    }
  };

  const refreshAll = () => {
    setPageError(null);
    void refreshHealth();
    void refreshJobs();
    if (selectedJob?.status === 'complete') void reloadResult();
  };

  const deviceOptions = health?.device.cuda ? ['auto', 'cpu', 'cuda'] : ['auto', 'cpu'];
  const drumBackends = health?.capabilities.drum_backends?.length ? health.capabilities.drum_backends : ['cnn', 'spectral'];

  return (
    <div className="app-shell" onDragOver={(event) => {
      if (!isViewer && event.dataTransfer.types.includes('Files')) { event.preventDefault(); setDragging(true); }
    }} onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false); }} onDrop={onDrop}>
      <header className="app-header">
        <div className="app-brand" aria-label="MusicScope"><span className="app-brand-mark" aria-hidden="true"><Waves size={18} /></span><span>MusicScope</span></div>
        <div className="header-song">
          <span className="header-label">{result ? (swipeOpen ? 'Drum review' : 'Song review') : 'Workspace'}</span>
          <h1 title={result?.filename ?? selectedJob?.filename}>{(result?.filename ?? selectedJob?.filename)?.replace(/\.(mp3|wav|flac)$/i, '') ?? 'Music review'}</h1>
        </div>
        <div className="header-actions" ref={headerActionsRef}>
          {!isViewer && <button className="button button-secondary import-button" aria-label="Import audio" onClick={() => fileInputRef.current?.click()} disabled={!!uploading}><Upload size={16} /><span>Import audio</span></button>}
          <div className="menu-anchor">
            <button className="button button-secondary" aria-label="Songs" onClick={() => setMenu(menu === 'library' ? null : 'library')} aria-expanded={menu === 'library'} aria-controls="library-panel"><FolderOpen size={16} /><span>Songs</span></button>
            {menu === 'library' && <section className="header-popover library-popover" id="library-panel" aria-label="Songs">
              <div className="popover-heading"><h2>Songs</h2><button className="icon-button" aria-label="Refresh songs" onClick={refreshAll} disabled={annotationSaving}><RefreshCw size={16} /></button></div>
              {jobs.length ? jobs.map((job) => (
                <button key={job.id} className="song-option" aria-current={job.id === selectedJobId ? 'true' : undefined} disabled={annotationSaving}
                  onClick={() => { setSelectedJobId(job.id); setPageError(null); setMenu(null); }}>
                  <strong title={job.filename}>{job.filename}</strong><small>{STATUS_LABELS[job.status]} · {formatDate(job.created_at)}</small>
                </button>
              )) : <p>{isViewer ? 'No synced songs yet.' : 'Import an audio file to get started.'}</p>}
            </section>}
          </div>
          <div className="menu-anchor">
            <button className="button button-secondary" aria-label="About" onClick={() => setMenu(menu === 'about' ? null : 'about')} aria-expanded={menu === 'about'} aria-controls="about-panel"><Info size={16} /><span>About</span></button>
            {menu === 'about' && <section className="header-popover about-popover" id="about-panel" aria-label="About this analysis">
              <div className="popover-heading"><h2>About</h2><button className="icon-button" aria-label="Close About" onClick={() => setMenu(null)}><X size={16} /></button></div>
              {result && <>
                <p>{result.sample_rate.toLocaleString('en-US')} Hz · {availableTracks.length} stems · {result.events.length} events · Revision {result.revision}</p>
                {result.warnings.length > 0 && <ul>{result.warnings.map((warning, index) => <li key={index}>{warning}</li>)}</ul>}
                <details><summary>Analysis metadata</summary><pre>{JSON.stringify({
                  ...result.provenance, grid: result.grid,
                  tracks: result.tracks.map(({ instrument, available, method }) => ({ instrument, available, method })),
                }, null, 2)}</pre></details>
                {selectedEvent && <details><summary>Selected event metadata</summary><pre>{JSON.stringify({
                  id: selectedEvent.id, source: selectedEvent.source, method: selectedEvent.method, original: selectedEvent.original,
                }, null, 2)}</pre></details>}
              </>}
              {!isViewer && <div className="analysis-settings">
                <h3>Local analysis settings</h3>
                <label>Compute device<select value={settings.device} onChange={(event) => setSettings({ ...settings, device: event.target.value as UploadSettings['device'] })}>{deviceOptions.map((device) => <option key={device} value={device}>{device === 'auto' ? 'Automatic' : device.toUpperCase()}</option>)}</select></label>
                <label>Separator<select value={settings.separator} onChange={(event) => setSettings({ ...settings, separator: event.target.value })}>{(health?.capabilities.separators?.length ? health.capabilities.separators : ['htdemucs', 'htdemucs_6s']).map((separator) => <option key={separator} value={separator}>{separator}</option>)}</select></label>
                <label>Drum detection<select value={settings.drumBackend} onChange={(event) => setSettings({ ...settings, drumBackend: event.target.value })}>{drumBackends.map((backend) => <option key={backend} value={backend}>{backend === 'cnn' ? 'CNN model' : backend === 'spectral' ? 'Spectral rules' : backend}</option>)}</select></label>
              </div>}
              {isViewer && <a href={withBasePath('/source.tar.gz')} download>Download MusicScope source</a>}
            </section>}
          </div>
          {result && <div className="menu-anchor">
            <button className="button button-primary" onClick={() => setMenu(menu === 'export' ? null : 'export')} aria-expanded={menu === 'export'} aria-controls="export-panel"><Download size={16} /><span>Export</span><ChevronDown className="export-chevron" size={14} /></button>
            {menu === 'export' && <section className="header-popover export-popover" id="export-panel" aria-label="Export annotations">
              <button className="song-option" onClick={() => void exportResult('csv')}>Export CSV</button>
              <button className="song-option" onClick={() => void exportResult('json')}>Export JSON</button>
            </section>}
          </div>}
        </div>
        {!isViewer && <input ref={fileInputRef} className="visually-hidden" type="file" accept=".mp3,.wav,.flac,audio/mpeg,audio/wav,audio/x-wav,audio/flac" onChange={onFileChange} />}
      </header>

      {uploading && <div className="upload-strip" role="status"><span>Uploading {uploading.filename}</span><progress value={uploading.progress} max="100" /></div>}
      {uploadError && <div className="error-strip" role="alert"><AlertCircle size={16} /><span>{uploadError}</span><button className="icon-button" aria-label="Dismiss upload error" onClick={() => setUploadError(null)}><X size={16} /></button></div>}
      {pageError && <div className="error-strip" role="alert"><AlertCircle size={16} /><span>{pageError}</span><button className="icon-button" aria-label="Dismiss error" onClick={() => setPageError(null)}><X size={16} /></button></div>}
      {dragging && <div className="drop-overlay"><Upload size={24} />Drop an audio file to import</div>}

      {result ? (
        <>
        <main className="review-page" hidden={swipeOpen}>
          <div className="review-toolbar">
            <div className="transport" role="group" aria-label="Playback">
              <button className="icon-button" aria-label="Go to start" title="Go to start" onClick={() => audio.seek(0)}><SkipBack size={17} /></button>
              <button className="play-button" data-playing={audio.playing} aria-label={audio.playing || audio.buffering ? 'Pause' : 'Play'}
                onClick={audio.togglePlayback} disabled={audio.mode === 'stems' && !availableTracks.length}>
                {audio.buffering ? <Loader2 size={18} className="spin" /> : audio.playing ? <Pause size={18} fill="currentColor" /> : <Play size={18} fill="currentColor" />}
              </button>
              <div className="transport-time"><strong>{formatTime(audio.position, 2)}</strong><span>/ {formatTime(result.duration)}</span></div>
              <button type="button" className="button loop-indicator" aria-label="Loop" aria-pressed={audio.loopEnabled}
                title={audio.loopEnabled ? 'Turn off loop' : 'Loop the selected range. Drag across the ruler to set a range.'}
                onClick={() => audio.setLoopEnabled(!audio.loopEnabled)}>
                <Repeat2 size={15} />
                <span>{audio.loopEnabled ? `${formatTime(audio.loopStart, 2)}–${formatTime(audio.loopEnd, 2)}` : 'Loop'}</span>
              </button>
              <div className="mode-switch" role="group" aria-label="Playback source">
                <button aria-pressed={audio.mode === 'stems'} title="Play separated instrument stems (enables Solo and Mute)" onClick={() => audio.changeMode('stems')} disabled={!availableTracks.length}>Stems</button>
                <button aria-pressed={audio.mode === 'original'} title="Play the original mixed audio (Solo and Mute are disabled)" onClick={() => audio.changeMode('original')}>Original</button>
                {audio.mode === 'drum_preview' && <span className="mode-active" title="Synthesized hits at the detected times">Drum preview</span>}
              </div>
              {audio.buffering && <span className="buffering-label" role="status">Buffering…</span>}
            </div>

            <div className="review-actions">
              {settingBar ? (
                <div className="grid-controls" role="group" aria-label="Set beat grid">
                  <span className="grid-pick-value">{anchorIndex == null ? '1. Click beat 1 on ruler' : 'Bar 1 at ' + formatTime(result.beats[anchorIndex], 2)}</span>
                  <select aria-label="Meter for bar 1" value={meterChoice} disabled={gridSaving} onChange={(event) => setMeterChoice(event.target.value)}>
                    <option value="">2. Choose meter</option><option value="4">4/4 meter</option><option value="3">3/4 meter</option>
                  </select>
                  <button className="button button-primary" disabled={anchorIndex == null || !['3', '4'].includes(meterChoice) || gridSaving} onClick={() => void applyGrid()}>{gridSaving ? 'Saving…' : 'Apply grid'}</button>
                  <button className="icon-button" aria-label="Cancel setting beat grid" title="Cancel" onClick={() => setSettingBar(false)} disabled={gridSaving}><X size={17} /></button>
                </div>
              ) : (
                <>
                  <div className="review-values">
                    <div className="tempo-anchor" ref={tempoMenuRef}>
                      {result.bpm == null ? (
                        <span className="tempo-reading">Tempo unknown</span>
                      ) : (
                        <button
                          type="button"
                          className="tempo-trigger"
                          aria-expanded={tempoMenuOpen}
                          aria-controls="tempo-panel"
                          title="Estimated BPM — click to switch half or double tempo display (does not change playback speed)"
                          onClick={() => setTempoMenuOpen((open) => !open)}
                        >
                          <strong>{Math.round(result.bpm * tempoMultiplier)} BPM</strong>
                          <small>{tempoMultiplier === 1 ? 'est.' : tempoMultiplier === 0.5 ? '½× display' : '2× display'}</small>
                          <ChevronDown size={12} aria-hidden="true" />
                        </button>
                      )}
                      {tempoMenuOpen && result.bpm != null && (
                        <section className="header-popover tempo-popover" id="tempo-panel" aria-label="Tempo display reading">
                          <div className="popover-heading">
                            <h2>Tempo display</h2>
                            <button className="icon-button" aria-label="Close tempo display" onClick={() => setTempoMenuOpen(false)}><X size={15} /></button>
                          </div>
                          <p>Automatic BPM can be half or double the perceived beat. This changes the displayed number only — playback speed stays the same.</p>
                          <div className="tempo-choices" role="group" aria-label="Tempo display multiplier">
                            {[
                              { value: 0.5, label: '½×' },
                              { value: 1, label: '1×' },
                              { value: 2, label: '2×' },
                            ].map((option) => (
                              <button
                                key={option.value}
                                type="button"
                                className="tempo-choice"
                                aria-pressed={tempoMultiplier === option.value}
                                onClick={() => { setTempoMultiplier(option.value); setTempoMenuOpen(false); }}
                              >
                                <span>{option.label}</span>
                                <strong>{Math.round(result.bpm! * option.value)} BPM</strong>
                              </button>
                            ))}
                          </div>
                        </section>
                      )}
                    </div>
                    <span title={result.grid.source === 'human' ? 'Human-confirmed bar meter' : 'Click Set beat grid to confirm bar 1 and meter'}>
                      {result.grid.source === 'human' && result.grid.beats_per_bar ? <strong>{result.grid.beats_per_bar}/4</strong>
                        : result.grid.source === 'model' && result.time_signature ? <><strong>{result.time_signature}</strong> <small>est.</small></>
                        : result.downbeats.length ? <><strong>4/4</strong> <small>assumed</small></> : 'Meter unknown'}
                    </span>
                  </div>
                  <button className="button button-secondary toolbar-utility" aria-label="Set beat grid" disabled={!result.beats.length || annotationSaving} title={result.beats.length ? 'Align bar 1 and confirm the meter' : 'No detected beats available'} onClick={() => { setTempoMenuOpen(false); startGrid(); }}><Flag size={15} /><span>Set beat grid</span></button>
                  <button className="button button-secondary toolbar-utility" aria-label="Add event" disabled={!availableTracks.length || annotationSaving} title="Add an event at the playhead" onClick={() => { setTempoMenuOpen(false); startNewEvent(); }}><Plus size={16} /><span>Add event</span></button>
                  {hasDrumEvents && <button ref={swipeLaunchRef} className="button swipe-launch" type="button"
                    title="Review detected drum hits (R)" aria-keyshortcuts="R" disabled={annotationSaving}
                    onClick={enterSwipe}><ListChecks size={16} />Review hits</button>}
                </>
              )}
            </div>
          </div>

          {audio.error && <div className="error-strip" role="alert"><AlertCircle size={16} /><span>{audio.error}</span><button className="icon-button" aria-label="Dismiss playback error" onClick={audio.clearError}><X size={16} /></button></div>}

          <div className="review-workspace">
            <Timeline key={result.id} active={!swipeOpen} reveal={timelineReveal} result={result}
              position={swipeOpen ? 0 : audio.position} playing={!swipeOpen && audio.playing} buffering={!swipeOpen && audio.buffering}
              seek={audio.seek} mode={audio.mode} muted={audio.muted} solo={audio.solo} toggleMute={audio.toggleMute} toggleSolo={audio.toggleSolo}
              drumMuted={audio.drumMuted} drumSolo={audio.drumSolo} toggleDrumMute={audio.toggleDrumMute} toggleDrumSolo={audio.toggleDrumSolo}
              loop={timelineLoop}
              onLoop={audio.selectLoop} settingBar={settingBar} anchorIndex={anchorIndex}
              onAnchor={pickGridAnchor}
              selectedEventId={selectedEventId} auditioningEventId={audio.auditioningEventId} auditionSource={audio.auditionSource}
              guideOpen={guideOpen} setGuideOpen={setGuideOpen}
              onSelectEvent={selectEvent} onSelectGroup={selectHitGroup} />

            {hitGroup && <section className="hit-picker" aria-label="Choose a drum hit">
              <div className="popover-heading"><h2>Choose a drum hit</h2><button className="icon-button" aria-label="Close hit picker" onClick={() => setHitGroup(null)}><X size={16} /></button></div>
              {hitGroup.map((event) => <button key={event.id} className="song-option" onClick={() => selectEvent(event)}>
                <strong>{event.event_type.replaceAll('_', ' ')} · {formatTime(event.timestamp, 3)}</strong>
                <small>{event.review_status === 'rejected' ? 'Rejected' : event.verified ? 'Verified' : 'Needs review'}</small>
              </button>)}
            </section>}

            {!swipeOpen && (selectedEvent || isNewEvent) && <EventInspector result={result} event={selectedEvent} isNew={isNewEvent}
              form={eventForm} setForm={setEventForm} onSave={saveEvent} onDelete={() => void deleteEvent()} saving={eventSaving}
              statusMessage={eventStatus} auditioningEventId={audio.auditioningEventId} auditionSource={audio.auditionSource}
              drumPreview={audio.mode === 'drum_preview'}
              onAudition={audio.auditionEvent} onClose={closeInspector} />}
          </div>
        </main>
        {swipeOpen && <SwipeReview key={result.id} result={result} audio={audio}
          threshold={reviewThreshold} onThreshold={changeReviewThreshold} onResult={applyReviewResult}
          onReload={reloadResult} onExit={exitSwipe} onBusy={setSwipeSaving}
          initialEventId={swipeInitialEventId} suspended={menu !== null} />}
        </>
      ) : (
        <main className="workspace-status">
          <section className="workspace-card">
            {loadingResult ? (
              <>
                <span className="workspace-emblem" aria-hidden="true"><Loader2 className="spin" size={24} /></span>
                <h2>Loading analysis…</h2>
              </>
            ) : selectedJob?.status === 'failed' ? (
              <>
                <span className="workspace-emblem workspace-emblem--error" aria-hidden="true"><AlertCircle size={24} /></span>
                <h2>Processing failed</h2>
                <p>{selectedJob.error || 'The local service did not provide error details.'}</p>
              </>
            ) : selectedJob?.status === 'running' || selectedJob?.status === 'queued' ? (
              <>
                <span className="workspace-emblem" aria-hidden="true"><Loader2 className="spin" size={24} /></span>
                <h2>{STATUS_LABELS[selectedJob.status]}</h2>
                <progress max="1" value={selectedJob.progress} />
              </>
            ) : selectedJob ? (
              <>
                <span className="workspace-emblem" aria-hidden="true"><Waves size={26} /></span>
                <h2>Waiting for analysis results</h2>
                <button className="button button-secondary" onClick={refreshAll}><RefreshCw size={16} />Reload</button>
              </>
            ) : (
              <>
                <span className="workspace-emblem" aria-hidden="true"><Waves size={28} /></span>
                <h2>{isViewer ? 'Review a synced song' : 'Open a song'}</h2>
                <p>{isViewer ? 'Choose a song from the library or sync a new analysis.' : 'Import a song to listen to its stems, review detections, and export annotations.'}</p>
                {isViewer ? (
                  <button className="button button-primary" onClick={() => setMenu('library')}><FolderOpen size={16} />Browse songs</button>
                ) : (
                  <div className="workspace-dropzone">
                    <button className="button button-primary" disabled={!!uploading} onClick={() => fileInputRef.current?.click()}><Upload size={16} />Import audio</button>
                    <small>Drop MP3, WAV, or FLAC anywhere · up to 200 MB / 10 min</small>
                  </div>
                )}
                <div className="workspace-pills" aria-hidden="true">
                  <span>Stem separation</span>
                  <span>Beat &amp; downbeat grid</span>
                  <span>Drum hit review</span>
                  <span>JSON / CSV export</span>
                </div>
                {jobs.length > 0 && (
                  <div className="workspace-recent">
                    <span className="workspace-recent-title">Recent analyses</span>
                    <div className="workspace-recent-list">
                      {jobs.slice(0, 3).map((job) => (
                        <button key={job.id} className="song-option" onClick={() => { setSelectedJobId(job.id); setPageError(null); }}>
                          <strong title={job.filename}>{job.filename}</strong>
                          <small>{STATUS_LABELS[job.status]} · {formatDate(job.created_at)}</small>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </section>
        </main>
      )}
    </div>
  );
}
