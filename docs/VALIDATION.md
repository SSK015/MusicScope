# Verification Record and Evaluation Plan

This document records MusicScope's core algorithmic invariants, synthetic smoke checks, and methodology for evaluating accuracy on real-world recordings.

## Automated invariants

1. **Core analyzer and API (`tests/`):**
   - Event timestamps remain in original audio seconds and are never silently quantized to the beat grid.
   - Concurrent labels on different classes (for example simultaneous Kick and Hi-hat) are preserved independently; deleting one event does not affect simultaneous events.
   - Beat fractions preserve eighth-note and arbitrary subdivision positions.
   - Unknown time signatures stay unknown unless beat and downbeat evidence is consistent.
   - Manual edits retain immutable initial predictions (`predictions.json`), reject stale revisions (`409`), and recover cleanly from interrupted journal writes.
   - MP3/WAV/FLAC decoding, HTTP byte-range streaming (`206`), and JSON/CSV exports serialize cleanly.
2. **Hosted inference-free viewer (`viewer/tests/`):**
   - Disables uploads and ML inference (`405`), enforces configurable `Host`/`Origin` boundaries (`400`/`403`), prevents private filesystem path leakage, and supports reversible SQLite annotation edits with optimistic locking.
   - Verifies segmented playback import validation (safe paths, exact track coverage, SHA-256 checksums, atomic generation publish).
3. **Frontend and Stage MV scene engine (`frontend/tests/`):**
   - Verifies timeline scaling, swipe drum review workflows, synchronized audio-clock transport, segment buffering, and deterministic Stage scene layout, harmony/chord presentation, and instrument track scheduling (`stageScene.test.ts`).

## Synthetic smoke runs

Real-inference smoke runs (`scripts/smoke.py`) exercise a 12-second synthetic 120 BPM mixture on CUDA and CPU using Demucs (`htdemucs` and experimental `htdemucs_6s`), Beat This! (`small0`), and the pinned 80-mel three-class drum CNN under bounded CPU/memory limits:

- Verified exact equal-length stem durations across all outputs.
- Verified all event timestamps lie within `[0, duration]`.
- Verified API JSON/CSV exports and confirmed all automatic detections start with `verified=false`.
- Synthetic smoke runs verify execution, output shapes, and time bounds; they do not establish musical recognition accuracy on real songs.

## Evaluating accuracy on real songs

Completed inference does not by itself establish transcription accuracy. When evaluating MusicScope on a real recording (such as a Public Domain / CC0 recording or a user's own legally acquired local audio file):

- Record the source audio format, duration, sample rate, and SHA-256 locally for reproducibility.
- Inspect the median BPM against a manually tapped tempo and check for half-tempo / double-tempo ambiguity.
- Confirm bar 1 and meter manually before relying on bar-numbered rulers; automatic 4/4 references remain provisional until verified.
- For drum evaluation, annotate representative intro, verse, chorus, and fill excerpts manually and measure per-class Kick/Snare/Hi-hat event precision and recall using one-to-one matching within an explicit onset tolerance (for example `±50 ms`). Do not substitute upstream frame-level F1 scores for song-level event accuracy.
- Listen to isolated stems alongside the original mix to check vocal/instrument leakage, reverberation sensitivity, and overlapping activity regions.
- Verify interactive browser playback, seeking, looping, Solo/Mute, and export behavior directly in a real browser, since unit tests mock `AudioContext`.
- For Stage MV rendering, inspect rendered keyframes (`--keyframes-only`) and compare 6-stem activation (`htdemucs_6s` or optional `BS-RoFormer-SW`) and `YourMT3+` note alignment against the audio.

## Notable engineering findings

- **Timeline coordinate consistency:** Waveform width, seek targets, beat lines, event regions, and playhead coordinates share a single `pixelsPerSecond = width / duration` scale across short and long recordings.
- **Drum CNN mel-band alignment:** The pinned upstream `drum_cnn.onnx` checkpoint expects 80 mel bands with `n_fft=1024`, whereas newer upstream README examples refer to a 96-mel architecture. The adapter matches the pinned 80-mel checkpoint metadata and SHA-256 (see [RESEARCH.md](RESEARCH.md)).
- **Windows frontend builds:** Vite resolves its project root to the real filesystem path to prevent build failures across Windows directory junctions.
