import { useEffect, useRef } from 'react';
import {
  BadgeCheck,
  CheckCircle2,
  ChevronDown,
  Headphones,
  Loader2,
  Plus,
  Trash2,
  X,
} from 'lucide-react';
import { formatTime, TRACKS } from './TimelineReview';
import type { AnalysisResult, EventItem, Instrument } from './types';
import './eventInspector.css';
import { reviewStatus } from './reviewWorkflow';

export type EventForm = {
  instrument: Instrument;
  timestamp: string;
  duration: string;
  eventType: string;
  bar: string;
  beat: string;
  subdivision: string;
};

export type EventInspectorProps = {
  result: AnalysisResult;
  event: EventItem | null;
  isNew: boolean;
  form: EventForm;
  setForm: (form: EventForm) => void;
  onSave: (verified: boolean) => void;
  onDelete: () => void;
  saving: boolean;
  statusMessage: string | null;
  auditioningEventId: string | null;
  auditionSource: Instrument | 'original' | 'drum_preview' | null;
  drumPreview: boolean;
  onAudition: (event: EventItem) => void;
  onClose: () => void;
};

const EVENT_TYPES: Record<Instrument, string[]> = {
  drums: ['kick', 'snare', 'hi_hat', 'closed_hi_hat', 'open_hi_hat', 'crash', 'ride', 'tom', 'unknown'],
  vocals: ['activity', 'onset'],
  bass: ['activity', 'onset'],
  guitar: ['activity', 'onset'],
  piano: ['activity', 'onset'],
  other: ['activity', 'onset'],
};

function trackMeta(instrument: Instrument) {
  return TRACKS.find((track) => track.key === instrument)
    ?? { key: instrument, label: instrument, color: '#a8b6c9' };
}

function displayEventType(value: string): string {
  return value.replace(/_/g, ' ');
}

export function EventInspector({
  result,
  event,
  isNew,
  form,
  setForm,
  onSave,
  onDelete,
  saving,
  statusMessage,
  auditioningEventId,
  auditionSource,
  drumPreview,
  onAudition,
  onClose,
}: EventInspectorProps) {
  const panelRef = useRef<HTMLElement | null>(null);
  const availableInstruments = Array.from(new Set(
    result.tracks.filter((track) => track.available).map((track) => track.instrument),
  ));
  const instrument = event && !isNew ? event.instrument : form.instrument;
  const eventTypes = EVENT_TYPES[instrument];
  const eventTypesForField = event && !isNew && !eventTypes.includes(form.eventType)
    ? [...eventTypes, form.eventType]
    : eventTypes;
  const eventStemAvailable = !!event && result.tracks.some(
    (track) => track.instrument === event.instrument && track.available,
  );
  const eventAuditioning = !!event && auditioningEventId === event.id;
  const auditionUsesSynthesized = !!event && event.instrument === 'drums' && (
    drumPreview || (eventAuditioning && auditionSource === 'drum_preview')
  );
  const auditionUsesOriginal = !!event && !auditionUsesSynthesized && (
    !eventStemAvailable || (eventAuditioning && auditionSource === 'original')
  );
  const auditionLabel = !event
    ? ''
    : auditionUsesSynthesized
      ? 'Synthesized ' + displayEventType(event.event_type) + ' clip'
      : auditionUsesOriginal
        ? 'Original audio clip'
        : event.instrument === 'drums'
          ? 'Drum stem'
          : trackMeta(event.instrument).label + ' clip';

  useEffect(() => {
    const handleKeyDown = (keyEvent: KeyboardEvent) => {
      if (keyEvent.key !== 'Escape' || keyEvent.defaultPrevented) return;
      keyEvent.preventDefault();
      onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  useEffect(() => {
    const panel = panelRef.current;
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    return () => {
      const active = document.activeElement;
      if (panel && active instanceof Node && panel.contains(active) && opener?.isConnected) opener.focus();
    };
  }, []);

  const updateForm = (patch: Partial<EventForm>) => setForm({ ...form, ...patch });
  const changeInstrument = (nextInstrument: Instrument) => {
    const nextTypes = EVENT_TYPES[nextInstrument];
    updateForm({
      instrument: nextInstrument,
      eventType: nextTypes.includes(form.eventType) ? form.eventType : nextTypes[0],
    });
  };

  const timestamp = Number(form.timestamp);
  const duration = Number(form.duration);
  const timingValid = form.timestamp !== '' && form.duration !== ''
    && Number.isFinite(timestamp) && timestamp >= 0 && timestamp <= result.duration
    && Number.isFinite(duration) && duration >= 0
    && timestamp + duration <= result.duration + 0.002;
  const positiveIntegerOrBlank = (value: string) => (
    value === '' || (Number.isInteger(Number(value)) && Number(value) >= 1)
  );
  const beatPositionValid = positiveIntegerOrBlank(form.bar)
    && positiveIntegerOrBlank(form.beat)
    && (form.subdivision === '' || (
      Number.isFinite(Number(form.subdivision))
      && Number(form.subdivision) >= 0
      && Number(form.subdivision) < 1
    ));
  const eventValid = timingValid && beatPositionValid;
  const newInstrumentValid = availableInstruments.includes(form.instrument);
  const newEventValid = eventValid && newInstrumentValid && eventTypes.includes(form.eventType);
  const noNewTracks = isNew && availableInstruments.length === 0;
  const eventUnavailable = !!form.timestamp && !!form.duration && !timingValid;
  const hasConfidence = !!event && event.confidence != null && Number.isFinite(event.confidence);

  return (
    <aside
      ref={panelRef}
      className="event-inspector"
      aria-label="Event inspector"
    >
      <header className="event-inspector__header">
        <div>
          <span className="event-inspector__eyebrow">Event inspector</span>
          <h2>{isNew ? 'Add event' : event ? 'Event details' : 'Review event'}</h2>
        </div>
        <button
          className="event-inspector__close"
          type="button"
          aria-label="Close event inspector"
          title="Close"
          onClick={onClose}
        >
          <X size={17} aria-hidden="true" />
        </button>
      </header>

      {event || isNew ? (
        <form
          className="event-inspector__form"
          onSubmit={(submitEvent) => {
            submitEvent.preventDefault();
            if (isNew && newEventValid && !saving) onSave(false);
          }}
        >
          {event && !isNew ? (
            <div className="event-inspector__summary">
              <span
                className="event-inspector__color"
                style={{ backgroundColor: trackMeta(event.instrument).color }}
                aria-hidden="true"
              />
              <div className="event-inspector__summary-copy">
                <strong>{trackMeta(event.instrument).label} · {displayEventType(event.event_type)}</strong>
                <span>{formatTime(event.timestamp, 2)} · {event.duration.toFixed(2)} s</span>
              </div>
              <span className={event.verified ? 'event-inspector__verified' : 'event-inspector__unverified'}>
                {reviewStatus(event) === 'accepted' ? <><BadgeCheck size={14} aria-hidden="true" />Accepted</>
                  : reviewStatus(event) === 'rejected' ? 'Rejected' : 'Unreviewed'}
              </span>
              <div className="event-inspector__score">
                <span>Detection score</span>
                <strong>{hasConfidence ? event.confidence?.toFixed(3) : 'Not provided'}</strong>
                {hasConfidence && event.confidence_kind === 'model' && <small>uncalibrated</small>}
                {hasConfidence && event.confidence_kind === 'heuristic' && <small>heuristic</small>}
              </div>
            </div>
          ) : (
            <p className="event-inspector__note">
              <Plus size={15} aria-hidden="true" />
              Add a labeled event to this audio.
            </p>
          )}

          {noNewTracks && (
            <p className="event-inspector__empty-tracks" role="status">
              No separate tracks available. New events need a separated track.
            </p>
          )}

          <div className="event-inspector__fields">
            <label className="event-inspector__field">
              <span>Time</span>
              <span className="event-inspector__unit-input">
                <input
                  required
                  type="number"
                  min="0"
                  max={result.duration}
                  step="0.001"
                  value={form.timestamp}
                  disabled={noNewTracks || saving}
                  onChange={(change) => updateForm({ timestamp: change.target.value })}
                  aria-label="Event time in seconds"
                />
                <span aria-hidden="true">s</span>
              </span>
            </label>

            <label className="event-inspector__field">
              <span>Duration</span>
              <span className="event-inspector__unit-input">
                <input
                  required
                  type="number"
                  min="0"
                  step="0.001"
                  value={form.duration}
                  disabled={noNewTracks || saving}
                  onChange={(change) => updateForm({ duration: change.target.value })}
                  aria-label="Event duration in seconds"
                />
                <span aria-hidden="true">s</span>
              </span>
            </label>

            {isNew && (
              <label className="event-inspector__field event-inspector__field--wide">
                <span>Instrument track</span>
                <span className="event-inspector__select-wrap">
                  <select
                    value={newInstrumentValid ? form.instrument : ''}
                    disabled={noNewTracks || saving}
                    onChange={(change) => changeInstrument(change.target.value as Instrument)}
                    aria-label="Instrument track"
                  >
                    {noNewTracks ? (
                      <option value="">No separate tracks available</option>
                    ) : (
                      <>
                        <option value="" disabled>Select a separate track</option>
                        {TRACKS.filter((track) => availableInstruments.includes(track.key)).map((track) => (
                          <option key={track.key} value={track.key}>{track.label}</option>
                        ))}
                      </>
                    )}
                  </select>
                  <ChevronDown size={15} aria-hidden="true" />
                </span>
              </label>
            )}

            <label className="event-inspector__field event-inspector__field--wide">
              <span>Event type</span>
              <span className="event-inspector__select-wrap">
                <select
                  value={form.eventType}
                  disabled={noNewTracks || saving || (isNew && !newInstrumentValid)}
                  onChange={(change) => updateForm({ eventType: change.target.value })}
                  aria-label="Event type"
                >
                  {eventTypesForField.map((eventType) => (
                    <option key={eventType} value={eventType}>{displayEventType(eventType)}</option>
                  ))}
                </select>
                <ChevronDown size={15} aria-hidden="true" />
              </span>
            </label>
          </div>

          {eventUnavailable && (
            <p className="event-inspector__validation" role="alert">
              Time and duration must fit within the audio.
            </p>
          )}

          {event && !isNew && (
            <>
              <div className="event-inspector__section-heading">
                <span>Beat position</span>
                <small>Separate from audio time.</small>
              </div>
              <div className="event-inspector__beat-fields">
                <label className="event-inspector__field">
                  <span>Bar</span>
                  <input
                    type="number"
                    min="1"
                    step="1"
                    placeholder="—"
                    value={form.bar}
                    disabled={saving}
                    onChange={(change) => updateForm({ bar: change.target.value })}
                  />
                </label>
                <label className="event-inspector__field">
                  <span>Beat</span>
                  <input
                    type="number"
                    min="1"
                    step="1"
                    placeholder="—"
                    value={form.beat}
                    disabled={saving}
                    onChange={(change) => updateForm({ beat: change.target.value })}
                  />
                </label>
                <label className="event-inspector__field">
                  <span>Subdivision</span>
                  <input
                    type="number"
                    min="0"
                    step="any"
                    placeholder="—"
                    value={form.subdivision}
                    disabled={saving}
                    onChange={(change) => updateForm({ subdivision: change.target.value })}
                  />
                </label>
              </div>
              {!beatPositionValid && (
                <p className="event-inspector__validation" role="alert">
                  Use positive whole numbers for bar and beat, and a subdivision from 0 up to (but not including) 1.
                </p>
              )}
            </>
          )}

          {event && !isNew && (
            <button
              type="button"
              className="button button-secondary event-inspector__audition"
              onClick={() => onAudition(event)}
              disabled={drumPreview && reviewStatus(event) === 'rejected'}
              title={drumPreview && reviewStatus(event) === 'rejected' ? 'Return this hit to review to hear it in the preview' : undefined}
              aria-busy={eventAuditioning}
            >
              {eventAuditioning
                ? <Loader2 size={15} className="spin" aria-hidden="true" />
                : <Headphones size={15} aria-hidden="true" />}
              <span>
                {eventAuditioning ? 'Auditioning · ' : 'Audition · '}{auditionLabel}
                {!auditionUsesOriginal && !auditionUsesSynthesized && event.instrument === 'drums' && <small> · includes other hits</small>}
              </span>
            </button>
          )}

          {statusMessage && (
            <p className="event-inspector__status" role="status" aria-live="polite">
              <CheckCircle2 size={15} aria-hidden="true" />
              {statusMessage}
            </p>
          )}

          <div className="event-inspector__actions">
            {event && !isNew && (
              <button
                type="button"
                className="button button-danger-ghost"
                onClick={onDelete}
                disabled={saving}
              >
                <Trash2 size={15} aria-hidden="true" />
                Delete
              </button>
            )}
            {event && !isNew && (
              <button
                type="button"
                className="button button-secondary"
                onClick={() => onSave(false)}
                disabled={saving || !eventValid}
              >
                Save
              </button>
            )}
            {event && !isNew && (
              <button
                type="button"
                className="button button-primary"
                onClick={() => onSave(true)}
                disabled={saving || !eventValid}
              >
                {saving ? <Loader2 size={15} className="spin" aria-hidden="true" /> : <BadgeCheck size={15} aria-hidden="true" />}
                Save &amp; verify
              </button>
            )}
            {isNew && (
              <button
                type="submit"
                className="button button-primary"
                disabled={saving || !newEventValid}
              >
                {saving ? <Loader2 size={15} className="spin" aria-hidden="true" /> : <Plus size={15} aria-hidden="true" />}
                Add event
              </button>
            )}
          </div>
        </form>
      ) : (
        <div className="event-inspector__empty">
          <strong>Select an event to edit.</strong>
          <span>Click the timeline to add a new event.</span>
        </div>
      )}
    </aside>
  );
}
