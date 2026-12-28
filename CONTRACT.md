# MusicScope Local API Contract, Version 1

The local FastAPI service serves the frontend and API at `http://127.0.0.1:8765`. The Vite development server uses port 5173 and proxies `/api` to port 8765.

## Endpoints

- `GET /api/health` → `{status, device:{cuda:boolean,name:string|null}, capabilities:{separators:string[],drum_backends:string[]}}`
- `POST /api/jobs` — multipart fields: `file`, `device` (`auto`/`cpu`/`cuda`), `separator` (`htdemucs`/`htdemucs_6s`), and `drum_backend` (`cnn`, the default, or `spectral`). Returns a Job.
- `GET /api/jobs` → `Job[]`
- `GET /api/jobs/{id}` → `Job`
- `GET /api/jobs/{id}/result` → `Result`
- `GET /api/jobs/{id}/audio/{stem}` → WAV; `stem` is `original`, `vocals`, `drums`, `bass`, `guitar`, `piano`, or `other`.
- `PATCH /api/jobs/{id}/events/{event_id}` — JSON fields: `timestamp?`, `duration?`, `event_type?`, `beat_position?`, `verified?`, `review_status?`, and required `revision:number`. Sets `source` to `human`, preserves the original prediction, and returns 409 on a revision conflict.
- `POST /api/jobs/{id}/review` — JSON fields: `revision`, `decision:accept|reject|reset`, and exactly one selector: `event_ids:string[]` or `minimum_confidence:number`. The threshold selector is accept-only, supports optional `instruments:string[]`, and selects only unreviewed events with a current finite score in `[0,1]` at or above the threshold. The operation is atomic, advances one revision, and returns the full Result. Missing IDs fail without partial changes; stale revision returns 409.
- `POST /api/jobs/{id}/events` — JSON fields: `timestamp`, `duration`, `instrument`, `event_type`, and `revision`. Adds a manually created event.
- `DELETE /api/jobs/{id}/events/{event_id}?revision=N` — deletes an event.
- `PUT /api/jobs/{id}/grid` — JSON fields: `beats_per_bar:3|4`, `first_downbeat_index:number`, and `revision:number`. Sets a manual grid; it is not an automatic meter claim.
- `GET /api/jobs/{id}/export?format=json|csv` — downloads the requested export.

The local analysis API accepts MP3, WAV, and FLAC uploads. The separate hosted viewer has no upload or inference route; see [viewer/README.md](viewer/README.md).

## Data shapes

**Job:** `{id,filename,status:queued|running|complete|failed,progress:0..1,stage,error:string|null,created_at,cached?:boolean}`

**Result:** `{schema_version:1,id,filename,duration,sample_rate,revision,bpm:number|null,beats:number[],downbeats:number[],time_signature:string|null,grid:{beats_per_bar:number|null,first_downbeat_index:number|null,source:unknown|human|model},tracks:Track[],events:Event[],warnings:string[],provenance:object}`

A model-generated 3/4 or 4/4 value is a candidate, not confirmed ground truth. `time_signature` is `null` when no meter is established. The model does not predict the denominator. Users can set a manual grid without moving or quantizing audio timestamps.

**Track:** `{instrument:vocals|drums|bass|guitar|piano|other,available:boolean,audio_url:string|null,method:string,peaks:number[]}`. `peaks` are normalized absolute-maximum bins evenly distributed across the track duration. A `waveform:number[]` for the original audio is also included. Tracks absent from a four-source Demucs result must be shown as unavailable.

**Event:** `{id,timestamp,duration,instrument,event_type,beat_position:{bar:number|null,beat:number|null,subdivision:number|null}|null,confidence:number|null,confidence_kind:model|heuristic|none,verified:boolean,review_status:unreviewed|accepted|rejected,source:model|heuristic|human,original:object|null,method:string}`. `subdivision` is a fraction in `[0,1)` of a beat; `0.5` is an eighth-note position when the beat is a quarter note. If meter is unknown, bar and beat positions default to `null`; the API does not invent 4/4. Timestamps always remain in original seconds. Editing beat metadata does not quantize the audio timestamp.

The CNN drum event types are `kick`, `snare`, and `hi_hat`. CNN scores are uncalibrated; the spectral fallback is an opt-in heuristic. Manual labels also support `unknown`, `closed_hi_hat`, `open_hi_hat`, `crash`, `ride`, and `tom`. Other event types include `activity`, `onset`, `note`, and `unknown`. Predictions start unverified and unreviewed. Legacy events without review_status are projected as accepted when verified, otherwise unreviewed. Explicit decisions preserve scores, set source to human, and retain an original snapshot. Accepted means verified=true; rejected/reset mean verified=false. Conflicting status and verified fields return 422. Content edits clear confidence and invalidate prior decisions unless an explicit decision accompanies the edit. Rejection preserves the event for inspection and export. Multiple events, including different drum labels, may share a timestamp.

## Frontend behavior

The React/TypeScript editor uses one Web Audio clock and simultaneous `AudioBufferSource` starts, with gain nodes for Solo/Mute. Track source durations stay aligned. Original audio can be played before stems load, but the original mix is not played together with the sum of the stems. The timeline supports zoom, horizontal scrolling, waveform display, beats and subdivisions, event lanes, event inspection and editing, manual meter and phase, saved analyses, progress and errors, and JSON/CSV export.

Kick, Snare, and Hi-hat are separate annotation rows over the shared drum stem, not isolated audio. When meter is unknown, the timeline may show an explicitly unconfirmed `1 & 2 & 3 & 4 &` reference count anchored at the first predicted downbeat. That display does not set a saved meter or change event verification. Drum preview reconstructs events as synthesized hits and provides independent drum Solo/Mute; rejected events are silent in this mode. The score-based review queue supports N (next), A (accept), X (reject), and Space (loop), with persisted decisions and per-threshold progress. In recorded-audio modes, selecting an event auditions the associated stem; if the instrument was not separated, it uses a labeled original-mix preview.

Swipe review uses the existing review endpoint for Keep/Remove/Undo and shares the same Result with the timeline. It does not change event schemas or export columns. Browser storage contains only presentation preferences and the current card ID; persisted event decisions remain owned by the active backend. The timeline shortcut R opens Swipe review; X rejects a selected event.
