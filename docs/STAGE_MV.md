# Stage MV Renderer Guide (V15.2)

MusicScope's Stage MV engine turns one or more local audio files into finished multi-track visualization MP4s featuring separated instrument lanes, drum hits, key/chord progressions, cover-art/vinyl backdrops, and synchronized lyrics.

## Engine Architecture

The Stage MV pipeline is split across focused, modular scripts:

- `scripts/make_mv.py`: One-command single-song and multi-song batch orchestrator with persistent model caching and a GIL-free two-process CUDA || NVENC pipeline.
- `scripts/stage_gpu_analysis.py`: CUDA-resident Drum CNN, cuFFT YIN melody tracking, Conv1d CQT harmony, HPSS chroma, and waveform peaks (zero librosa/ONNX overhead on CUDA).
- `scripts/stage_instruments.py`: Fast FP16 `htdemucs_6s` 6-stem separation (default, with optional `--separator roformer` for `BS-RoFormer-SW`) plus `YourMT3+` sparse token-grouped top-2 MoE transcription (`channels_last`, cached BF16 adapter, direct `mido` extraction).
- `scripts/stage_harmony.py`: Stem-based key and chord progression decoding (`decode_chords_from_chroma` and CPU fallback).
- `scripts/stage_node_bridge.py`: Persistent `NodeSceneSession` bridging `frontend/src/stageScene.ts`, decoupled `AudioPreencodeJob`, and GIL-free render worker management.
- `scripts/stage_gpu_renderer.py`: Native Numba AVX2 Direct-NV12 frame synthesizer + PyAV `h264_nvenc` / `libx264` encoder (~2,000 FPS native rendering on modern CPUs/GPUs).
- `scripts/render_stage_video.py`: Unified stage video renderer supporting `--renderer {auto,gpu,browser}`, adaptive multi-model `whisper_cache`, and headless Chromium/Edge fallback.

## Supported Environment & Prerequisites (v1)

- **Officially supported in v1:** **Windows 10/11 (x64) + NVIDIA GeForce RTX 30 / 40 Series GPU** (8 GB+ VRAM recommended for CUDA analysis and `h264_nvenc`). Support for macOS, Linux, other GPU families, and standalone CPU mode is currently in development.
- **Python environment:** Python 3.10–3.12 (3.11 recommended) with PyTorch + `torchaudio`, `requirements.txt`, and `requirements-stage.txt`:
  ```bash
  pip install -r requirements.txt
  pip install -r requirements-stage.txt
  ```
- **Node.js 22+ & `esbuild`:** Run `npm ci` inside `frontend/` so `esbuild` is available under `frontend/node_modules/.bin/`.
- **Chromium-based browser (used for `--combined` / `--renderer browser`):** Microsoft Edge, Google Chrome, or Chromium installed locally, or set `MUSICSCOPE_BROWSER`.

## Model Directory Layout

MusicScope never commits pretrained checkpoints into Git. Place or cache Stage checkpoints under `models/` (or set `MUSICSCOPE_MODELS_DIR`):

- **Demucs (`htdemucs_6s` / `htdemucs`):** Cached automatically under `TORCH_HOME` (`models/torch/`) on first use.
- **YourMT3+ (multi-instrument transcription):** `models/mt3/yourmt3/last.ckpt` from [mimbres/YourMT3](https://huggingface.co/mimbres/YourMT3) (or override via `MUSICSCOPE_YOURMT3_CKPT`).
- **faster-whisper (adaptive lyrics):** Downloaded on demand unless `HF_HUB_OFFLINE=1` is set. Uses `base` for English and automatically upgrades to `small` for Mandarin (`zh`) and Japanese (`ja`) while reusing language detection across songs.
- **BS-RoFormer-SW (optional `--separator roformer`):** `models/bs_roformer/` containing the `.ckpt` and YAML config (or override via `MUSICSCOPE_ROFORMER_DIR`).

## Lyric Language Support

- **v1 supported languages:** **Mandarin (`zh`)**, **Japanese (`ja`)**, and **English (`en`)** via adaptive local Whisper (`base` for English, automatic upgrade to `small` for `zh` with Simplified Mandarin prompting and `ja`). By default, auto-lyrics enforce this verified v1 whitelist so unsupported auto-detected languages fall back cleanly to vocal melody crystals without loading `small`. Set `MUSICSCOPE_LYRIC_LANGS=all` (or comma-separated ISO codes) to override the auto-lyric whitelist; explicit `.lrc` sidecars (`--lyrics` or auto-discovered) work for any language without restriction.
- **Post-v1 roadmap:** Cantonese, Hokkien (Min Nan), and Korean.

## One-Command & Batch Usage (`scripts/make_mv.py`)

```bash
# Single full song at 720p30 (default)
python scripts/make_mv.py path/to/song.mp3

# Pipelined multi-song batch export
python scripts/make_mv.py song1.mp3 song2.flac song3.wav --output-dir output/

# Pure fast MV export (skip writing ~238 MB per-song Web Studio WAV/JSON cache)
python scripts/make_mv.py song1.mp3 song2.flac --no-web-cache

# Full song at 1080p60 with explicit visual style
python scripts/make_mv.py path/to/song.flac --1080p --style golden

# Automatic 20-second climax highlight
python scripts/make_mv.py path/to/song.wav --highlight 20 --1080p

# Act 1 layer-by-layer buildup followed by full-mix highlight
python scripts/make_mv.py path/to/song.mp3 --combined --1080p

# Manual range with .lrc sidecar and custom backdrop image
python scripts/make_mv.py path/to/song.mp3 --start 62 --duration 20 --lyrics path/to/song.lrc --bg-image cover.jpg

# Select separator or renderer explicitly
python scripts/make_mv.py path/to/song.mp3 --separator htdemucs_6s --renderer gpu
python scripts/make_mv.py path/to/song.mp3 --separator roformer --instruments on
python scripts/make_mv.py path/to/song.ogg --renderer browser --no-multi-instruments --highlight 20
```

Supported audio formats: `.mp3`, `.flac`, `.wav`, `.m4a`, `.aac`, `.ogg`, `.opus`, `.aiff`, `.aif`, `.wma`.

## Key CLI Options

| Flag | Default | Purpose |
|---|---|---|
| `audio [audio ...]` | *(required)* | One or more local audio file paths |
| `--output` / `--output-dir` | `output/` | Explicit MP4 path (single song) or destination folder |
| `--no-web-cache` | off | Skip writing persistent Web Studio WAV/JSON cache for faster MV-only export |
| `--highlight N` | `0` | Render an `N`-second climax highlight instead of the full song |
| `--start` / `--duration` | full song | Manual clip window in seconds |
| `--combined` | off | Act 1 layer-by-layer stem buildup followed by full-mix highlight |
| `--1080p` / `--width` / `--height` / `--fps` | `1280x720@30` | Output resolution & frame rate (`--1080p` sets `1920x1080@60`) |
| `--style` | `auto` | `auto`, `golden`, `anthem`, `aurora`, or `cyber` |
| `--renderer` | `auto` | `auto` (prefers native GPU/NVENC), `gpu`, or `browser` |
| `--encoder` | `auto` | `auto` (prefers `h264_nvenc`), `nvenc`, `x264`, or `webcodecs` |
| `--separator` | `auto` | `auto` (prefers fast FP16 `htdemucs_6s`), `htdemucs_6s`, or `roformer` |
| `--instruments` | `auto` | `auto` (runs YourMT3+ on expanded instrumentals & `--combined`), `on`, or `off` |
| `--no-multi-instruments` | off | Skip 6-stem + YourMT3+ multi-instrument analysis |
| `--lyrics` | auto | Explicit `.lrc` sidecar file (matching sidecars are also discovered automatically) |
| `--bg-image` / `--bg-vinyl` | `auto` | Custom backdrop image and vinyl backdrop control (`auto`, `on`, `off`) |
| `--key` | auto | Override detected musical key (e.g., `"D Major"`, `"F# minor"`) |
| `--quality` | `balanced` | Encoding quality preset: `high`, `balanced`, `lite` |
| `--workers` | `0` (`auto`) | Parallel render shards (browser mode) |
| `--device` | `auto` | Compute device: `auto`, `cuda`, or `cpu` |

## Style Profiles (`--style`)

| Profile | Visual Palette & Mood |
|---|---|
| `auto` | Selects a palette automatically from song energy, tempo, and mode |
| `golden` | Warm amber/gold spotlight aesthetic for ballads, acoustic, and nostalgic tracks |
| `anthem` | High-contrast stage lighting suited for rock, bands, and climactic choruses |
| `aurora` | Cool luminous ribbons suited for classical, strings, piano, and ambient pieces |
| `cyber` | Neon high-energy palette suited for electronic, synth-heavy, and fast tracks |

## Advanced Rendering (`scripts/render_stage_video.py`)

When you already have a completed job directory under `data/<job-id>/`, you can re-render with different styles, framing, or renderers without repeating audio analysis:

```bash
# Export inspection keyframes without encoding video
python scripts/render_stage_video.py --job-dir data/<job-id> --keyframes-only --keyframes-dir output/keyframes

# Export a 4-style comparison sheet
python scripts/render_stage_video.py --job-dir data/<job-id> --keyframes-only --keyframes-dir output/styles --style-showcase

# Render with native GPU renderer or browser fallback explicitly
python scripts/render_stage_video.py --job-dir data/<job-id> --output output/demo.mp4 --auto-highlight 20 --renderer gpu --encoder nvenc
```

## Reference Local Benchmarks

Measured locally on a **Windows laptop with NVIDIA RTX 4060 Laptop (8 GB VRAM)** rendering **full songs at 720p30** (native GPU renderer + `h264_nvenc` + adaptive Whisper):

| Workload | Measured Wall Time | Notes |
|---|---|---|
| Warm local daemon / cached models (3–4 min EN / JA / ZH song) | **~6.5–8.5 s** | End-to-end audio to finished MP4 |
| Warm local daemon (6m24s orchestral *Summer*) | **~16.5 s** | Includes `YourMT3+` Piano / Violin / Cello transcription |
| Cold single-shot CLI | **11.2 s** (3m14s EN), **13.0 s** (3m41s JA), **21.8 s** (6m24s *Summer*) | Includes Python & model startup |
| Multi-song pipelined batch (steady state) | **~4.45 s / song** | Two-process CUDA \|\| NVENC overlap |
| 4-song cold batch | **6.46 s / song** (`--no-web-cache`), **6.58 s / song** (with full Web Studio cache) | Amortizes startup across tracks |
| 6-song mixed batch (28 min total audio) | **60.65 s total** | EN / JA / ZH + orchestral tracks |

Actual wall times vary by GPU generation, CPU AVX2 throughput, song duration, resolution (`720p30` vs `--1080p` 60 fps), and whether models are already cached locally.

## Environment Variables

| Variable | Purpose |
|---|---|
| `MUSICSCOPE_DATA` | Override job storage directory (default: `data/`) |
| `MUSICSCOPE_MODELS_DIR` | Override root model cache directory (default: `models/`) |
| `MUSICSCOPE_SEPARATOR` | Default 6-stem separator (`auto`, `htdemucs_6s`, `roformer`) |
| `MUSICSCOPE_ROFORMER_DIR` | Explicit directory containing optional BS-RoFormer-SW `.ckpt` + config |
| `MUSICSCOPE_YOURMT3_CKPT` | Explicit path to YourMT3+ `last.ckpt` |
| `MUSICSCOPE_RENDERER` | Default Stage renderer (`auto`, `gpu`, `browser`) |
| `MUSICSCOPE_ENCODER` | Default video encoder (`auto`, `nvenc`, `x264`, `webcodecs`) |
| `MUSICSCOPE_BROWSER` | Explicit path to Chromium / Edge / Chrome binary (browser fallback) |
| `MUSICSCOPE_ESBUILD` | Explicit path to `esbuild` binary |
| `MUSICSCOPE_RENDER_WORKERS` | Override parallel browser shard count |
| `MUSICSCOPE_LYRIC_LANGS` | Override auto-lyric language whitelist (default: `en,zh,ja`; set `all` or comma-separated ISO codes) |
| `MUSICSCOPE_ROFORMER_CHUNK_SIZE` | Override BS-RoFormer chunk size for VRAM tuning |
| `MUSICSCOPE_YOURMT3_MAX_TOKENS` | Cap per-segment YourMT3+ decode tokens |
