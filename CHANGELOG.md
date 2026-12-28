# Changelog

All notable changes to MusicScope are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **Stage MV Engine (V15.2) (`scripts/make_mv.py`, `scripts/render_stage_video.py`, `scripts/stage_gpu_renderer.py`, `scripts/stage_gpu_analysis.py`, `scripts/stage_node_bridge.py`):**
  - Native Numba AVX2 Direct-NV12 + PyAV `h264_nvenc` / `libx264` Stage renderer with automatic headless Chromium/Edge fallback (`--renderer {auto,gpu,browser}`).
  - CUDA-resident Drum CNN, cuFFT YIN melody, Conv1d CQT harmony, HPSS chroma, and waveform peak pipeline (`scripts/stage_gpu_analysis.py`).
  - Persistent `NodeSceneSession` bridge, decoupled audio pre-encoding, persistent model caching, and GIL-free two-process CUDA || NVENC execution (`scripts/stage_node_bridge.py`).
  - Multi-song pipelined batch CLI (`audio [audio ...]`) and `--no-web-cache` fast MV-only export mode.
  - Fast FP16 `htdemucs_6s` default 6-stem separation (with optional `--separator roformer` for `BS-RoFormer-SW`), plus `YourMT3+` sparse token-grouped top-2 MoE transcription with direct `mido` extraction (`scripts/stage_instruments.py`) and `decode_chords_from_chroma` (`scripts/stage_harmony.py`).
  - Adaptive local `faster-whisper` vocal lyric support enforcing the verified v1 whitelist (**Mandarin**, **Japanese**, **English**; `base` -> `small` auto-upgrade with Simplified Mandarin prompting and graceful vocal-crystal fallback for unsupported languages; configurable via `MUSICSCOPE_LYRIC_LANGS`) plus unrestricted `.lrc` sidecar discovery.
  - Deterministic Canvas2D scene engine and tests (`frontend/src/stageScene.ts`, `frontend/src/stageCanvasRenderer.ts`, `frontend/tests/stageScene.test.ts`) with 4 visual styles (`golden`, `anthem`, `aurora`, `cyber`), Act 1 `--combined` buildup, and `--highlight` mode.
- **Public Open-Source Readiness:**
  - Added GitHub Actions CI (`.github/workflows/ci.yml`), issue/PR templates, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `requirements-stage.txt`, and `docs/STAGE_MV.md`.
  - Parameterized hosted viewer host/origin allowlist via `MUSICSCOPE_ORIGIN` and `MUSICSCOPE_ALLOWED_ORIGINS` and parameterized deployment verification scripts.
  - Updated `THIRD_PARTY.md` and `docs/RESEARCH.md` with verified code vs. weight/binary license provenance for all core and Stage MV dependencies.

### Removed
- Removed proprietary container conversion utilities, host-specific deployment identifiers, and internal development validation notes.

## [0.1.0] - 2026-12-13

### Added
- Local FastAPI + React/TypeScript/Vite music analysis studio with Demucs (`htdemucs` / `htdemucs_6s`), Beat This! (`small0`), and pinned 3-class ONNX drum CNN.
- Synchronized Web Audio timeline with zoom, pan, looping, Solo/Mute, non-destructive event editing, JSON/CSV export, swipeable drum review workspace, and bar-folded rhythm grid.
- Lightweight inference-free hosted viewer (`viewer/`) with segmented MP3 playback, SQLite persistence, and Linux/Nginx deployment tools (`deploy/`).
