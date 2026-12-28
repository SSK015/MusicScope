<div align="center">

# MusicScope

**Turn any song into a polished music video automatically on your PC.**

[![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL--3.0--only-blue.svg)](LICENSE)
[![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB.svg)](https://www.python.org/)
[![Node.js 22+](https://img.shields.io/badge/Node.js-22%2B-339933.svg)](https://nodejs.org/)
[![CI](https://github.com/SSK015/MusicScope/actions/workflows/ci.yml/badge.svg)](https://github.com/SSK015/MusicScope/actions/workflows/ci.yml)

**English** | [简体中文](README_zh.md)

</div>

<p align="center">
  <img src="docs/assets/stage-demo.gif" alt="MusicScope Full-Band Stage MV Demo — Vocals, Lyrics, Guitar, Bass, Drums, Chords (Public Domain)" width="880" />
  <br />
  <sub>Public Domain full-band demo rendered locally with MusicScope: <em>Blue Aces — USAF Heritage of America Band</em> (PD-USGov) + Van Gogh <em>The Starry Night</em> (PD).</sub>
</p>

---

- **Instant Audio-to-MV**: Turn any song into a polished music video automatically, with no editing or prompts.
- **Ultra-Fast on Your Computer (only 5 seconds for a 4-minute song)**: Create full music videos in moments, completely offline and private.
- **Music-Aware Visuals**: Automatically weaves each song's instruments, chords, lyrics, and cover art into a tailored visual stage.

---

## Compatibility & Roadmap

| Scope | Current v1 Support | In Development |
|---|---|---|
| **OS & Hardware** | **Windows 10/11 (x64) + NVIDIA RTX 30 / 40 Series GPU** (8 GB+ VRAM recommended) | macOS, Linux, other GPU families, and CPU-only mode |
| **Auto-Lyrics** | **Mandarin (`zh`)**, **Japanese (`ja`)**, **English (`en`)** (plus `.lrc` files in any language) | Cantonese, Hokkien (Min Nan), Korean |

---

## Quick Start (Windows + NVIDIA RTX 30 / 40 Series)

**Requirements:** Windows 10/11 (x64), NVIDIA GeForce RTX 30 / 40 Series GPU, Python 3.10–3.12 (3.11 recommended), Node.js 22+ with `npm`, and at least 8 GB free RAM & disk space.

```powershell
git clone https://github.com/SSK015/MusicScope.git
Set-Location MusicScope

# 1. Set up base environment and Web Studio
.\scripts\setup.ps1 -Device cuda

# 2. Install Stage MV GPU renderer, multi-instrument, and lyrics packages
.\.venv\Scripts\pip.exe install -r requirements-stage.txt

# 3. Generate a Stage MV from any local audio file
.\.venv\Scripts\python.exe scripts\make_mv.py path\to\song.mp3
```

> If PowerShell blocks script execution for the current session, run `powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -Device cuda`.

---

## Common Stage MV Commands

Supported formats: `.mp3`, `.flac`, `.wav`, `.m4a`, `.aac`, `.ogg`, `.opus`, `.aiff`, `.aif`, `.wma`.

```bash
# Single full song at 720p30 (all active tracks enabled from frame 1)
python scripts/make_mv.py path/to/song.mp3

# Pipelined multi-song batch (fast MV-only export, skips large Web Studio WAV cache)
python scripts/make_mv.py song1.mp3 song2.flac song3.ogg --no-web-cache

# 20-second climax highlight at 1080p60 with golden theme
python scripts/make_mv.py path/to/song.mp3 --highlight 20 --1080p --style golden

# Act 1 layer-by-layer stem buildup followed by full-mix highlight
python scripts/make_mv.py path/to/song.mp3 --combined --1080p
```

---

## Visual Styles & Lyric Languages

<p align="center">
  <img src="docs/assets/pd-showcase.png" alt="MusicScope Stage Modes — Full-Band Score vs Orchestral Waterfall (Public Domain)" width="880" />
</p>

### 4 Adaptive Visual Styles (`--style`)

| Style | Mood & Visual Palette |
|---|---|
| `auto` | Adapts automatically to song energy, tempo, cover art, and mode |
| `golden` | Warm amber spotlight aesthetic for ballads, acoustic, and nostalgic tracks |
| `anthem` | High-contrast stage lighting for rock, full bands, and climactic choruses |
| `aurora` | Luminous cool ribbons for classical, strings, piano, and ambient pieces |
| `cyber` | High-energy neon stage for electronic, synth-heavy, and fast tracks |

### Lyric Language Support

- **v1 Supported Languages:** **Mandarin (`zh`)**, **Japanese (`ja`)**, and **English (`en`)** — auto-lyrics enforce this verified v1 whitelist via adaptive local Whisper (`base` for English, automatic upgrade to `small` with Simplified Mandarin prompting for `zh`, and `small` for `ja`). Other auto-detected languages gracefully fall back to vocal melody crystals (override via `MUSICSCOPE_LYRIC_LANGS=all` or comma-separated ISO codes), while `.lrc` sidecars remain unrestricted for any language.
- **Post-v1 Roadmap:** Cantonese, Hokkien (Min Nan), and Korean.

---

## Local Web Studio & Hosted Viewer

In addition to one-command Stage MV rendering, MusicScope includes a synchronized local Web Studio (`.\scripts\start.ps1` -> `http://127.0.0.1:8765`) for detailed inspection and verification:

- **Synchronized Web Audio Engine:** Shared audio clock across the original mix and separated stems with Solo, Mute, zoom, pan, and beat-aligned looping.
- **Non-Destructive Event Editing & Swipe Drum Review:** Preserves original-second timestamps, keeps concurrent drum classes independent, and provides swipeable hit review cards, a bar-folded rhythm grid, and JSON/CSV export.
- **Optional Inference-Free Hosted Viewer (`viewer/`):** Lightweight FastAPI + SQLite viewer with segmented MP3 playback and Nginx HTTP Basic Auth deployment scripts ([deploy/README.md](deploy/README.md)).

<details>
<summary><strong>Architecture Overview</strong></summary>

```mermaid
flowchart LR
    Audio["Local Audio\n(Single or Batch)"] --> GPU["GPU / Base Analysis\nhtdemucs_6s + Beat This! + Drum CNN\n+ GPU YIN / CQT Harmony"]
    Audio --> Multi["Multi-Instrument & Lyrics\nYourMT3+ (mido) + Adaptive Whisper / LRC"]
    GPU --> Bridge["Node Scene Bridge\nstageScene.ts + Persistent Session"]
    Multi --> Bridge
    Bridge --> Render["Native AVX2/NVENC Renderer\n(or Headless Browser Fallback)"]
    Render --> MP4["MP4 Output\n(720p30 / 1080p60)"]
    GPU --> WebUI["Local Web Studio\nFastAPI + React/Vite\nEdit, Verify, JSON/CSV"]
    WebUI --> Viewer["Optional Hosted Viewer\nInference-Free FastAPI + SQLite"]
```

</details>

---

## Models & Licensing Transparency

MusicScope's first-party source code is licensed under **AGPL-3.0-only** ([LICENSE](LICENSE)). Pretrained model weights and external binaries are **not** committed to this repository and remain governed by their respective upstream terms. See [THIRD_PARTY.md](THIRD_PARTY.md) and [docs/RESEARCH.md](docs/RESEARCH.md) for complete provenance.

| Component | Role | Code License | Weights / Binary Terms |
|---|---|---|---|
| [Demucs](https://github.com/facebookresearch/demucs) (`htdemucs` / `htdemucs_6s`) | Web Studio separation & default fast FP16 6-stem Stage backend | MIT | Scientific use only ([upstream note](https://github.com/facebookresearch/demucs/issues/327)) |
| [Beat This!](https://github.com/CPJKU/beat_this) (`small0`) | Beat & downbeat tracking | MIT | MIT |
| [Frame-Level Drum Classifier](https://github.com/FrancescoZumo/frame_level_drum_classifier) | 3-class drum CNN (ONNX / CUDA-resident) | AGPL-3.0 | No separate weight license declared upstream |
| [mt3-infer](https://github.com/openmirlab/mt3-infer) + [YourMT3+](https://huggingface.co/mimbres/YourMT3) + [mido](https://github.com/mido/mido) | Multi-instrument note transcription | MIT / Apache-2.0 | Apache-2.0 |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Adaptive local vocal lyrics (ZH / JA / EN) | MIT | MIT (OpenAI Whisper weights) |
| [PyAV (`av`)](https://github.com/PyAV-Org/PyAV) / [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | Hardware NVENC / x264 video & audio encoding | BSD-3-Clause / BSD-2-Clause | Wheels / external FFmpeg binaries carry LGPL/GPL terms; not vendored |
| [Numba](https://github.com/numba/numba) & [Pillow](https://github.com/python-pillow/Pillow) | Native AVX2 Direct-NV12 Stage renderer | BSD-2-Clause / MIT-CMU | Installed via pip |
| [bs-roformer-infer](https://github.com/openmirlab/bs-roformer-infer) *(optional)* | Alternative `--separator roformer` 6-stem backend | MIT | Community weights; upstream license unspecified |
| [esbuild](https://esbuild.github.io/) | Bundles Stage TypeScript scene & renderer | MIT | Installed via `frontend/node_modules` |

---

## Testing & Verification

```bash
# Backend unit & API tests (cross-platform)
pytest tests/

# Linux deploy importer tests (POSIX / CI)
pytest deploy/test_import_segments.py

# Inference-free hosted viewer tests
PYTHONPATH=viewer pytest viewer/tests

# Frontend & Stage scene tests + production typecheck/build
cd frontend && npm test && npm run build

# English-only first-party source check (README_zh.md exempt)
python scripts/check_english.py
```

---

## Privacy, Scope, and Documentation

- **Local-only processing:** Audio, stems, and model caches remain on your machine (`data/` and `models/` are gitignored).
- **No copyrighted media bundled:** Users supply their own legally acquired or Public Domain / CC0 audio files. All official repository demos use Public Domain recordings.
- **Predictions are proposals, not ground truth:** Automatic drum events begin unverified, confidence scores are uncalibrated, and automatic meter stays provisional until confirmed.
- **Docs:** [Stage MV Guide & Benchmarks](docs/STAGE_MV.md) · [API Contract](CONTRACT.md) · [Model Research](docs/RESEARCH.md) · [Verification Plan](docs/VALIDATION.md) · [Hosted Viewer](viewer/README.md) · [Linux Deployment](deploy/README.md) · [Third-Party Notices](THIRD_PARTY.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
