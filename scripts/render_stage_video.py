"""Offline deterministic 60fps Stage Mode MP4 exporter using Headless Chromium and FFmpeg."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import http.server
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf

if __package__:
    from .stage_harmony import compute_chords_and_key
    from .stage_instruments import ROFORMER_STEMS, ensure_multi_instrument_analysis
else:
    from stage_harmony import compute_chords_and_key
    from stage_instruments import ROFORMER_STEMS, ensure_multi_instrument_analysis

ROOT = Path(__file__).resolve().parents[1]
LANE_STEMS = {"drums": "drums", "bass": "bass", "harmony": "other", "vocals": "vocals"}
STEM_NAMES = ("original", *LANE_STEMS.values())
MIN_REL_RMS = 0.055
MIN_ACTIVE_SHARE = 0.035
VALID_MODES = ("pianoroll", "rhythmgame", "melody", "core", "ribbons", "horizon")
VALID_STYLES = ("auto", "anthem", "cyber", "golden", "aurora")
VALID_VINYL_MODES = ("auto", "on", "off")
VALID_INSTRUMENT_MODES = ("auto", "on", "off")
QUALITY_PRESETS: dict[str, tuple[str, str, str]] = {
    "high": ("17", "fast", "256k"),
    "balanced": ("21", "fast", "192k"),
    "lite": ("24", "veryfast", "160k"),
}
NVENC_PRESETS: dict[str, tuple[str, str]] = {
    "high": ("19", "p5"),
    "balanced": ("23", "p4"),
    "lite": ("26", "p3"),
}
VALID_QUALITIES = tuple(QUALITY_PRESETS.keys())
VALID_ENCODERS = ("auto", "webcodecs", "nvenc", "x264")
VALID_RENDERERS = ("auto", "gpu", "browser")
WEBCODECS_BASE_BITRATE: dict[str, int] = {
    "high": 4_200_000,
    "balanced": 2_400_000,
    "lite": 1_500_000,
}
_NVENC_CACHE: dict[str, bool] = {}


def _detect_nvenc(ffmpeg_exe: str) -> bool:
    cached = _NVENC_CACHE.get(ffmpeg_exe)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [
                ffmpeg_exe, "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x144:d=0.1:r=30",
                "-frames:v", "2", "-c:v", "h264_nvenc", "-preset", "p4",
                "-f", "null", "-",
            ],
            capture_output=True,
            timeout=10,
            check=False,
        )
        ok = proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    _NVENC_CACHE[ffmpeg_exe] = ok
    return ok


def _video_encoder_args(ffmpeg_exe: str, quality: str, encoder: str, *, sharded: bool, x264_threads: int) -> tuple[list[str], str]:
    crf, preset, _ = QUALITY_PRESETS[quality]
    nv_cq, nv_preset = NVENC_PRESETS[quality]
    choice = encoder if encoder != "auto" else ("nvenc" if _detect_nvenc(ffmpeg_exe) else "x264")
    if choice == "nvenc":
        args = [
            "-c:v", "h264_nvenc",
            "-preset", nv_preset,
            "-rc", "vbr",
            "-cq", nv_cq,
            "-b:v", "0",
            "-pix_fmt", "yuv420p",
        ]
        if sharded:
            args.extend(["-bf", "0", "-video_track_timescale", "90000"])
        return args, "h264_nvenc"
    args = [
        "-c:v", "libx264",
        "-threads", str(max(1, x264_threads)),
        "-preset", preset,
        "-crf", crf,
        "-pix_fmt", "yuv420p",
    ]
    if sharded:
        args.extend(["-bf", "0", "-video_track_timescale", "90000"])
    return args, "libx264"


def _stage_jpeg_command(ffmpeg_exe: str, source: Path, destination: Path | None) -> list[str]:
    """Decode one image into a bounded JPEG for the local browser."""
    return [
        ffmpeg_exe, "-nostdin", "-y", "-loglevel", "error", "-filter_threads", "2",
        "-threads", "2", "-i", str(source), "-map", "0:v:0", "-frames:v", "1",
        "-an", "-sn", "-dn", "-vf",
        "scale='min(2048,iw)':'min(2048,ih)':force_original_aspect_ratio=decrease",
        "-threads", "2", "-c:v", "mjpeg", "-q:v", "2",
        *(["-f", "image2", "-update", "1", str(destination)]
          if destination is not None else ["-f", "image2pipe", "pipe:1"]),
    ]


def _is_stage_jpeg(data: bytes) -> bool:
    return len(data) > 4 and data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")


def load_stage_artwork(job_dir: Path, bg_image: Path | None, ffmpeg_exe: str) -> tuple[bytes | None, str]:
    """Load custom art or cache the original input's embedded cover as cover.jpg."""
    if bg_image is not None:
        if not bg_image.is_file():
            raise FileNotFoundError(f"Background image not found: {bg_image}")
        try:
            proc = subprocess.run(_stage_jpeg_command(ffmpeg_exe, bg_image, None),
                                  capture_output=True, timeout=60, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Unable to decode background image {bg_image}: {exc}") from exc
        if proc.returncode != 0 or not _is_stage_jpeg(proc.stdout):
            detail = proc.stderr.decode("utf-8", errors="replace").strip()[-500:]
            raise ValueError(f"Unable to decode background image {bg_image}: {detail or 'no image stream'}")
        return proc.stdout, "custom"

    source = job_dir / "input"
    if not source.is_file():
        audio_extensions = {".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wav", ".aiff", ".aif", ".wma"}
        source = next((path for path in sorted(job_dir.glob("input.*"))
                       if path.is_file() and path.suffix.lower() in audio_extensions), source)
    if not source.is_file():
        return None, "none"

    cover = job_dir / "cover.jpg"
    if cover.is_file() and cover.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        cached = cover.read_bytes()
        if _is_stage_jpeg(cached):
            return cached, "embedded"

    fd, temporary_name = tempfile.mkstemp(prefix=".stage-cover-", suffix=".jpg", dir=job_dir)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        try:
            proc = subprocess.run(_stage_jpeg_command(ffmpeg_exe, source, temporary),
                                  capture_output=True, timeout=60, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None, "none"
        if proc.returncode != 0:
            return None, "none"
        data = temporary.read_bytes()
        if not _is_stage_jpeg(data):
            return None, "none"
        os.replace(temporary, cover)
        return data, "embedded"
    finally:
        temporary.unlink(missing_ok=True)


def find_browser_executable() -> str:
    env_bin = os.environ.get("MUSICSCOPE_BROWSER")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge") or "",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for item in candidates:
        if item and Path(item).is_file():
            return str(item)
    raise RuntimeError("No Chromium or Edge executable found. Set MUSICSCOPE_BROWSER.")


def find_esbuild_executable() -> str:
    env_bin = os.environ.get("MUSICSCOPE_ESBUILD")
    candidates = [
        Path(env_bin) if env_bin else Path(""),
        ROOT / "frontend" / "node_modules" / ".bin" / ("esbuild.exe" if os.name == "nt" else "esbuild"),
        ROOT / "frontend" / "node_modules" / "@esbuild" / "win32-x64" / "esbuild.exe",
        ROOT / "frontend" / "node_modules" / ".bin" / ("esbuild.cmd" if os.name == "nt" else "esbuild"),
        ROOT / "tools" / ("esbuild.exe" if os.name == "nt" else "esbuild"),
        shutil.which("esbuild") or "",
    ]
    for item in candidates:
        if item and str(item) != "." and Path(item).is_file():
            return str(item)
    raise RuntimeError("esbuild not found under frontend/node_modules/.bin or tools/. Run npm ci in frontend/.")


def _spectral_profile(data: np.ndarray, rate: int) -> dict[str, float]:
    """Sample short windows throughout a track, ignoring rests and low-level bleed."""
    size = 4096
    if len(data) < size:
        return {}
    starts = np.linspace(0, len(data) - size, min(640, 1 + len(data) // size), dtype=int)
    windows = np.stack([data[i:i + size].mean(axis=1) for i in starts])
    spectrum = np.abs(np.fft.rfft(windows * np.hanning(size)))[:, 1:]
    freqs = np.fft.rfftfreq(size, 1 / rate)[1:]
    loudness = np.linalg.norm(spectrum, axis=1)
    selected = spectrum[loudness >= max(1e-6, np.percentile(loudness, 70) * 0.3)]
    if not len(selected):
        return {}
    power = selected ** 2
    norm = selected / np.maximum(selected.sum(axis=1, keepdims=True), 1e-9)
    return {
        "brightness": round(float(np.median(norm @ freqs)), 2),
        "flatness": round(float(np.median(np.exp(np.log(power + 1e-12).mean(1)) / power.mean(1))), 6),
        "subShare": round(float(power[:, freqs < 85].sum() / power.sum()), 4),
    }


def _find_roformer_stem(job_dir: Path, stem: str) -> Path | None:
    candidate = job_dir / "stems_6s" / f"{stem}.wav"
    return candidate if candidate.is_file() else None


def _measure_stem_envelope(path: Path, hz: int) -> tuple[np.ndarray, float, float]:
    data, sr = sf.read(path, always_2d=True, dtype="float32")
    hop = max(1, round(sr / hz))
    # Measure stereo power directly. Downmixing first would cancel out-of-phase material.
    energy = np.einsum("ij,ij->i", data, data) / data.shape[1]
    rms = math.sqrt(float(energy.mean(dtype=np.float64))) if len(energy) else 0.0
    samples = len(energy) // hop * hop
    env = np.sqrt(energy[:samples].reshape(-1, hop).mean(axis=1)) if samples else np.array([rms])
    p95 = float(np.percentile(env, 95))
    return env, rms, p95


def analyze_stems(job_dir: Path, hz: int = 100) -> tuple[dict, Path, dict]:
    """Gate htdemucs stems in the original mix's units, cross-checking vocals with BS-RoFormer-SW when available."""
    master = _find_stem_audio(job_dir, "original") or job_dir / "input"
    if not master.is_file():
        raise FileNotFoundError(f"No original audio file found in {job_dir}")
    envelopes, stats = {}, {}
    for name in STEM_NAMES:
        path = master if name == "original" else _find_stem_audio(job_dir, name)
        if path is None:
            stats[name] = {"rms": 0, "relRms": 0, "p95": 0, "activeShare": 0, "active": False}
            continue
        data, sr = sf.read(path, always_2d=True, dtype="float32")
        hop = max(1, round(sr / hz))
        energy = np.einsum("ij,ij->i", data, data) / data.shape[1]
        rms = math.sqrt(float(energy.mean(dtype=np.float64))) if len(energy) else 0
        samples = len(energy) // hop * hop
        env = np.sqrt(energy[:samples].reshape(-1, hop).mean(axis=1)) if samples else np.array([rms])
        p95 = float(np.percentile(env, 95))
        if name == "original":
            original_rms, original_p95 = max(rms, 1e-8), max(p95, 1e-8)
        rel_rms = rms / original_rms
        share = float(np.mean(env > 0.015 * original_p95))
        active = rel_rms >= MIN_REL_RMS and share >= MIN_ACTIVE_SHARE
        # htdemucs often bleeds solo flute/whistle/violin leads into vocals.wav.
        # When BS-RoFormer-SW vocals exist, require both separators to agree and
        # use the cleaner RoFormer vocal envelope for visuals and gating.
        if name == "vocals":
            roformer_voc = _find_roformer_stem(job_dir, "vocals")
            if roformer_voc is not None:
                rof_env, rof_rms, rof_p95 = _measure_stem_envelope(roformer_voc, hz)
                rof_rel = rof_rms / original_rms
                rof_share = float(np.mean(rof_env > 0.015 * original_p95))
                active = active and rof_rel >= MIN_REL_RMS and rof_share >= MIN_ACTIVE_SHARE
                env, rms, p95, rel_rms, share = rof_env, rof_rms, rof_p95, rof_rel, rof_share
        stats[name] = {
            "rms": rms, "relRms": rel_rms, "p95": p95, "activeShare": share,
            "active": active,
        }
        if name in ("other", "bass") and stats[name]["active"]:
            stats[name].update(_spectral_profile(data, sr))
        envelopes[name] = np.round(env.astype(float), 6).tolist()
    return envelopes, master, stats


def analyze_stems_from_arrays(
    orig_audio: np.ndarray,
    four_audio: dict[str, np.ndarray],
    sr: int,
    master_path: Path,
    hz: int = 100,
    *,
    preloaded_orig_env: tuple[np.ndarray, float, float] | None = None,
    preloaded_stem_envs: dict[str, tuple[np.ndarray, float]] | None = None,
) -> tuple[dict, Path, dict]:
    """Compute 100 Hz envelopes and stem stats in parallel from in-RAM float32 arrays (zero disk I/O)."""
    envelopes: dict = {}
    stats: dict = {}
    hop = max(1, round(sr / hz))

    def _measure_arr(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
        data = arr[:, None] if arr.ndim == 1 else arr
        energy = np.einsum("ij,ij->i", data, data) / max(1, data.shape[1])
        rms = math.sqrt(float(energy.mean(dtype=np.float64))) if len(energy) else 0.0
        samples = len(energy) // hop * hop
        env = np.sqrt(energy[:samples].reshape(-1, hop).mean(axis=1)) if samples else np.array([rms], dtype=np.float32)
        p95 = float(np.percentile(env, 95))
        return env, rms, p95

    def _work(item: tuple[str, np.ndarray]) -> tuple[str, np.ndarray, float, float, dict[str, float]]:
        name, arr = item
        if name == "original" and preloaded_orig_env is not None and hz == 100:
            env, rms, p95 = preloaded_orig_env
        elif preloaded_stem_envs is not None and name in preloaded_stem_envs and hz == 100 and name != "other":
            env, p95 = preloaded_stem_envs[name]
            rms = math.sqrt(float(np.mean(env.astype(np.float64) ** 2))) if len(env) else 0.0
        else:
            env, rms, p95 = _measure_arr(arr)
        spec = _spectral_profile(arr[:, None] if arr.ndim == 1 else arr, sr) if name in ("other", "bass") else {}
        return name, env, rms, p95, spec

    items: list[tuple[str, np.ndarray]] = [("original", orig_audio)]
    for name in LANE_STEMS.values():
        arr = four_audio.get(name)
        if arr is not None:
            items.append((name, arr))

    measured: dict[str, tuple[np.ndarray, float, float, dict[str, float]]] = {}
    with ThreadPoolExecutor(max_workers=min(5, len(items))) as pool:
        for name, env, rms, p95, spec in pool.map(_work, items):
            measured[name] = (env, rms, p95, spec)

    orig_env, orig_rms, orig_p95, _ = measured["original"]
    original_rms = max(orig_rms, 1e-8)
    original_p95 = max(orig_p95, 1e-8)
    stats["original"] = {
        "rms": orig_rms,
        "relRms": orig_rms / original_rms,
        "p95": orig_p95,
        "activeShare": float(np.mean(orig_env > 0.015 * original_p95)),
        "active": True,
    }
    envelopes["original"] = np.round(orig_env.astype(np.float64), 3).tolist()

    for name in LANE_STEMS.values():
        entry = measured.get(name)
        if entry is None:
            stats[name] = {"rms": 0, "relRms": 0, "p95": 0, "activeShare": 0, "active": False}
            continue
        env, rms, p95, spec = entry
        rel_rms = rms / original_rms
        share = float(np.mean(env > 0.015 * original_p95))
        active = rel_rms >= MIN_REL_RMS and share >= MIN_ACTIVE_SHARE
        stats[name] = {
            "rms": rms,
            "relRms": rel_rms,
            "p95": p95,
            "activeShare": share,
            "active": active,
        }
        if active and spec:
            stats[name].update(spec)
        envelopes[name] = np.round(env.astype(np.float64), 3).tolist()

    return envelopes, master_path, stats


def compute_high_res_envelopes(job_dir: Path, hz: int = 100) -> tuple[dict, Path]:
    envelopes, master, _ = analyze_stems(job_dir, hz)
    return envelopes, master


def _find_stem_audio(job_dir: Path, stem: str) -> Path | None:
    for ext in (".wav", ".flac", ".mp3"):
        candidate = job_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _read_span(path: Path, first: int, samples: int, tail: int, rate: int) -> np.ndarray:
    """Read just the requested stereo interval plus real post-roll for a crossfade."""
    with sf.SoundFile(path) as source:
        a = round(first * source.samplerate / rate)
        b = round((first + samples + tail) * source.samplerate / rate)
        if source.channels not in (1, 2) or len(source) + 1 < round((first + samples) * source.samplerate / rate):
            raise ValueError(f"{path.name} cannot cover the selected interval in mono or stereo.")
        source.seek(a)
        data = source.read(b - a, dtype="float32", always_2d=True)
        if source.samplerate != rate:
            import librosa
            data = librosa.resample(data, orig_sr=source.samplerate, target_sr=rate, axis=0)
    if len(data) < samples + tail:
        data = np.pad(data, ((0, samples + tail - len(data)), (0, 0)), mode="edge")
    return np.broadcast_to(data[:samples + tail], (samples + tail, 2))


def _raised_cosine(samples: int) -> np.ndarray:
    return np.sin(np.linspace(0, np.pi / 2, samples, dtype=np.float32))[:, None] ** 2


def build_deconstruction_audio(job_dir: Path, start: float, end: float, output_wav: Path | None, *,
                               active_lanes: list[str] | None = None,
                               highlight: tuple[float, float] | None = None,
                               audio_stage_stems: list[list[str]] | None = None) -> dict:
    """Build sample-locked cumulative passes, optionally followed by the master highlight."""
    stems_6s = job_dir / "stems_6s"
    use_roformer_stages = bool(
        audio_stage_stems
        and len(audio_stage_stems) >= 2
        and all((stems_6s / f"{name}.wav").is_file() for name in ROFORMER_STEMS)
    )
    if use_roformer_stages:
        layers = [group[-1] if i < len(audio_stage_stems) - 1 else "full"
                  for i, group in enumerate(audio_stage_stems)]
        paths: list[Path | None] = []
    else:
        if active_lanes is None:
            _, _, stats = analyze_stems(job_dir)
            active_lanes = [lane for lane, stem in LANE_STEMS.items() if stats[stem]["active"]]
        layers = [lane for lane in LANE_STEMS if lane in active_lanes]
        if len(layers) < 2:
            return {"stageCount": 0, "layers": [], "stageRms": []}
        paths = [_find_stem_audio(job_dir, LANE_STEMS[lane]) for lane in layers]
        if any(path is None for path in paths):
            raise ValueError("An active lane has no corresponding audio stem.")
    if not (0 <= start < end and np.isfinite(end)):
        raise ValueError("Invalid deconstruction loop boundaries.")
    master = _find_stem_audio(job_dir, "original") or job_dir / "input"

    rate = sf.info(master if master.is_file() else (stems_6s / "other.wav" if use_roformer_stages else paths[0])).samplerate
    first, last = round(start * rate), round(end * rate)
    samples = last - first
    fade = round(rate * 0.030)
    if samples < 2 * fade:
        raise ValueError("The chosen loop is too short for a 30 ms crossfade.")
    mix_start = round(highlight[0] * rate) if highlight else 0
    mix_samples = round(highlight[1] * rate) - mix_start if highlight else 0
    handoff = min(round(rate * 0.28), mix_samples // 2)
    tail = max(fade, handoff)
    passes = np.zeros((len(layers), samples + tail, 2), dtype=np.float32)
    if use_roformer_stages and audio_stage_stems is not None:
        for i, stem_group in enumerate(audio_stage_stems):
            stems_for_pass = list(ROFORMER_STEMS) if i == len(audio_stage_stems) - 1 else [
                s for s in stem_group if s in ROFORMER_STEMS
            ]
            for stem_name in stems_for_pass:
                passes[i] += _read_span(stems_6s / f"{stem_name}.wav", first, samples, tail, rate)
    else:
        for i, path in enumerate(paths):
            passes[i] = _read_span(path, first, samples, tail, rate)
            if i:
                passes[i] += passes[i - 1]

    # Preserve the mix balance. If destructive interference flattens a step,
    # attenuate the earlier pass rather than boosting or limiting the new stem.
    levels = np.sqrt(np.mean(passes[:, :samples] ** 2, axis=(1, 2), dtype=np.float64))
    if np.any(~np.isfinite(levels)) or np.any(levels < 1e-7):
        raise ValueError("A selected loop layer has no usable signal.")
    for i in range(len(layers) - 2, -1, -1):
        gain = min(1.0, 0.97 * levels[i + 1] / levels[i])
        passes[i] *= gain
        levels[i] *= gain

    # Use outgoing post-roll, never overlap the timed parts of consecutive
    # passes. The Nth downbeat and the handoff retain their exact sample indices.
    blend = _raised_cosine(fade)
    passes[0, :fade] *= blend
    for i in range(1, len(layers)):
        passes[i, :fade] = passes[i - 1, samples:samples + fade] * (1 - blend) + passes[i, :fade] * blend
    hook_samples = samples * len(layers)
    timeline = np.empty((hook_samples + mix_samples, 2), dtype=np.float32)
    timeline[:hook_samples] = passes[:, :samples].reshape(-1, 2)
    if highlight:
        mix = timeline[hook_samples:]
        mix[:] = _read_span(master, mix_start, mix_samples, 0, rate)
        ramp = _raised_cosine(handoff)
        mix[:handoff] = passes[-1, samples:samples + handoff] * (1 - ramp) + mix[:handoff] * ramp
    outro = min(round(rate * 0.45), mix_samples // 2) if highlight else fade
    timeline[-outro:] *= 1 - _raised_cosine(outro)
    peak = float(np.max(np.abs(timeline)))
    if not np.isfinite(peak) or peak <= 1e-8:
        raise ValueError("No usable audio in the selected intervals.")
    timeline *= 0.88 / peak
    if output_wav is not None:
        sf.write(output_wav, timeline, rate, subtype="FLOAT")
    stages = timeline[:hook_samples].reshape(len(layers), samples, 2)
    return {
        "start": first / rate, "end": last / rate, "sampleRate": rate,
        "stageCount": len(layers), "layers": layers, "samplesPerStage": samples,
        "crossfadeSamples": fade, "hookSamples": hook_samples, "handoffSamples": handoff,
        "highlightStart": mix_start / rate if highlight else None, "highlightSamples": mix_samples,
        "totalSamples": len(timeline),
        "stageRms": np.sqrt(np.mean(stages ** 2, axis=(1, 2), dtype=np.float64)).tolist(),
    }


def _highlight_gain(audio: Path, start: float, duration: float) -> float:
    """Keep the original mix dynamics and leave headroom for lossy audio encoding."""
    with sf.SoundFile(audio) as source:
        source.seek(round(start * source.samplerate))
        blocks = source.blocks(blocksize=65536, frames=round(duration * source.samplerate), dtype="float32")
        peak = max((float(np.abs(block).max()) for block in blocks), default=0)
    return min(1.0, 0.85 / max(peak, 1e-6))


def compute_melody_contours(
    job_dir: Path,
    hz: int = 100,
    *,
    stem_stats: dict | None = None,
    skip_harmony_cqt: bool = False,
    preloaded_stems: dict[str, np.ndarray] | None = None,
    sample_rate: int = 44100,
    parallel: bool = True,
) -> tuple[list[dict], list[dict]]:
    """Extract 100 Hz monophonic vocal/bass contours and optional polyphonic CQT chord bars."""
    import librosa
    from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
    from scipy.signal import find_peaks, resample_poly
    contours: list[dict] = []
    harmony_bars: list[dict] = []
    target_sr = 16000
    hop = max(1, int(round(target_sr / hz)))
    if stem_stats is None:
        _, _, stem_stats = analyze_stems(job_dir, hz)

    def _resample_mono(data: np.ndarray, sr: int, dst_sr: int) -> np.ndarray:
        mono = data.mean(axis=1) if data.ndim == 2 else data
        if sr == dst_sr:
            return mono.astype(np.float32, copy=False)
        g = math.gcd(int(sr), dst_sr)
        return resample_poly(mono, dst_sr // g, int(sr) // g).astype(np.float32, copy=False)

    def extract_monophonic(stem: str, role: str, fmin: float, fmax: float, zcr_max: float) -> dict | None:
        if not stem_stats.get(stem, {}).get("active"):
            return None
        # Band-limit vocals (fmax=900 Hz) to 8 kHz and bass (fmax=255 Hz) to 4 kHz at 50 Hz,
        # then upsample 2x to 100 Hz (~3x faster YIN with <0.04 semitone median difference).
        eff_sr = 4000 if role == "bass" else 8000
        eff_frame = 256 if role == "bass" else 512
        eff_hz = min(hz, 50)
        eff_hop = max(1, int(round(eff_sr / eff_hz)))
        upsample = max(1, int(round(hz / eff_hz)))
        if preloaded_stems is not None and stem in preloaded_stems:
            ys = _resample_mono(preloaded_stems[stem], sample_rate, eff_sr)
        else:
            audio_path = (
                (_find_roformer_stem(job_dir, "vocals") if stem == "vocals" else None)
                or _find_stem_audio(job_dir, stem)
            )
            if audio_path is None:
                return None
            data, sr = sf.read(str(audio_path), always_2d=True, dtype="float32")
            ys = _resample_mono(data, sr, eff_sr)
        f0 = librosa.yin(
            ys,
            fmin=fmin,
            fmax=fmax,
            sr=eff_sr,
            frame_length=eff_frame,
            hop_length=eff_hop,
            trough_threshold=0.14,
        )
        rms = librosa.feature.rms(y=ys, frame_length=eff_frame, hop_length=eff_hop)[0]
        zcr = librosa.feature.zero_crossing_rate(y=ys, frame_length=eff_frame, hop_length=eff_hop)[0]
        flat = librosa.feature.spectral_flatness(y=ys, n_fft=eff_frame, hop_length=eff_hop)[0]
        n = min(len(f0), len(rms), len(zcr), len(flat))
        f0, rms, zcr, flat = f0[:n], rms[:n], zcr[:n], flat[:n]
        ref = max(1e-5, float(np.percentile(rms, 99.0)))
        norm_rms = np.clip(rms / ref, 0.0, 1.15)
        # Scale ZCR threshold slightly since Nyquist is halved relative to 16 kHz.
        zcr_lim = min(0.45, zcr_max * (16000.0 / eff_sr) * 0.72)
        voiced = (
            (norm_rms > 0.082)
            & (zcr < zcr_lim)
            & (flat < 0.16)
            & (f0 > fmin * 1.03)
            & (f0 < fmax * 0.97)
        )
        midi = median_filter(librosa.hz_to_midi(np.clip(f0, fmin, fmax)), size=3 if upsample >= 2 else 7)
        if role == "lead":
            smooth = uniform_filter1d(ys, size=3)
            pad_half = eff_frame // 2
            frames = librosa.util.frame(np.pad(smooth, (pad_half, pad_half)), frame_length=eff_frame, hop_length=eff_hop)
            lags = np.rint(eff_sr / librosa.midi_to_hz(midi)).astype(int).clip(1, eff_frame // 4)
            span_a = eff_frame // 8
            span_b = (eff_frame * 3) // 4
            for start in range(0, n, 512):
                stop = min(n, start + 512)
                chunk = frames[:, start:stop].T
                a = chunk[:, span_a:span_b]
                b = np.take_along_axis(chunk, np.arange(span_a, span_b) + lags[start:stop, None], axis=1)
                norm = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
                periodic = (a * b).sum(axis=1) > 0.58 * np.maximum(norm, 1e-9)
                voiced[start:stop] |= periodic & (norm_rms[start:stop] > 0.16) & (flat[start:stop] < 0.12)
        if upsample > 1:
            midi = np.repeat(midi, upsample)
            norm_rms = np.repeat(norm_rms, upsample)
            voiced = np.repeat(voiced, upsample)
        return {
            "instrument": stem,
            "role": role,
            "midi": np.round(midi.astype(np.float64), 2).tolist(),
            "energy": np.round(norm_rms.astype(np.float64), 4).tolist(),
            "voiced": voiced.astype(np.uint8).tolist(),
        }

    mono_specs = [
        ("vocals", "lead", 105.0, 900.0, 0.18),
        ("bass", "bass", 35.0, 255.0, 0.17),
    ]
    if parallel:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for item in pool.map(lambda s: extract_monophonic(*s), mono_specs):
                if item is not None:
                    contours.append(item)
    else:
        for spec in mono_specs:
            item = extract_monophonic(*spec)
            if item is not None:
                contours.append(item)

    harm_stem = "other"
    has_pre_harm = (not skip_harmony_cqt) and (preloaded_stems is not None and harm_stem in preloaded_stems)
    audio_path = None if (skip_harmony_cqt or has_pre_harm) else _find_stem_audio(job_dir, harm_stem)
    if stem_stats.get(harm_stem, {}).get("active") and (has_pre_harm or audio_path):
        cqt_sr = 11025
        cqt_hz = min(hz, 50)
        cqt_hop = max(1, int(round(cqt_sr / cqt_hz)))
        if has_pre_harm and preloaded_stems is not None:
            y_cqt = _resample_mono(preloaded_stems[harm_stem], sample_rate, cqt_sr)
        else:
            assert audio_path is not None
            data, sr = sf.read(str(audio_path), always_2d=True, dtype="float32")
            y_cqt = _resample_mono(data, sr, cqt_sr)
        cqt = np.abs(
            librosa.cqt(
                y_cqt,
                sr=cqt_sr,
                hop_length=cqt_hop,
                fmin=librosa.note_to_hz("C2"),
                n_bins=61,  # Both endpoints of C2 through C7.
                bins_per_octave=12,
            )
        )
        cqt_up = max(1, int(round(hz / cqt_hz)))
        if cqt_up > 1:
            cqt = np.repeat(cqt, cqt_up, axis=1)
        ref = max(1e-5, float(np.percentile(cqt, 99.2)))
        # Long low-frequency CQT windows otherwise dominate the three
        # strongest notes. Compensate gently for register, retaining only
        # measured peaks. Reduce bass bleed when a separate bass stem exists.
        midi_bins = np.arange(36, 97)
        solo = not any(stem_stats.get(stem, {}).get("active") for stem in ("vocals", "drums"))
        balance = np.clip(2.0 ** ((midi_bins - 56) / (30 if solo else 36)), 0.62, 1.48 if solo else 1.4)
        # Attenuate ultra-high bins (> C6) where string overtones and cymbal bleed dominate.
        balance[midi_bins > 84] *= np.linspace(1.0, 0.52 if solo else 0.48, int(np.sum(midi_bins > 84)))
        if stem_stats.get("bass", {}).get("active"):
            balance[midi_bins < 48] *= 0.48
        cn = np.clip(cqt * balance[:, None] / ref, 0.0, 1.15)
        cn_s = uniform_filter1d(cn, size=5 if solo else 4, axis=1)
        # Use neighborhood contrast (local_bg) ONLY for onset triggering. Once a key is
        # struck, track its own string decay floor so loud chord tones 2-4 semitones
        # away (e.g. A4 next to F#4) never prematurely chop off a sustained note.
        local_max = cn_s == maximum_filter1d(cn_s, size=3, axis=0)
        local_bg = uniform_filter1d(cn_s, size=9, axis=0)
        trigger = local_max & (cn_s > local_bg * (1.30 if solo else 1.28)) & (cn_s > (0.27 if solo else 0.30))

        min_frames = max(10, int(round(0.22 * hz)))
        restrike_min = int(round(0.28 * hz))
        merge_gap = int(round((0.20 if solo else 0.16) * hz))
        grace_frames = 4  # Ignore brief 40 ms unison-string beating / vibrato dips.
        max_hold_frames = int(round(3.6 * hz))
        abs_floor = 0.165 if solo else 0.20
        decay_ratio = 0.31 if solo else 0.35
        n_frames = cn_s.shape[1]
        raw_bars: list[dict] = []
        for bin_idx in range(cn_s.shape[0]):
            trig_row = median_filter(trigger[bin_idx].astype(np.uint8), size=7)
            sig = cn_s[bin_idx]
            adj_lo = cn_s[bin_idx - 1] if bin_idx > 0 else np.zeros(n_frames, dtype=np.float32)
            adj_hi = cn_s[bin_idx + 1] if bin_idx + 1 < cn_s.shape[0] else np.zeros(n_frames, dtype=np.float32)
            adj_max = np.maximum(adj_lo, adj_hi)
            runs: list[list[int]] = []
            i = 0
            while i < n_frames:
                if trig_row[i]:
                    attack_peak = float(np.max(sig[i:min(n_frames, i + 14)]))
                    hold_floor = max(abs_floor, attack_peak * decay_ratio)
                    running_peak = attack_peak
                    j = i + 1
                    dip_count = 0
                    last_active = i + 1
                    while j < n_frames and j - i < max_hold_frames:
                        val = float(sig[j])
                        if val > running_peak:
                            running_peak = val
                        # Split only on a clear decay dip followed by a genuine fresh re-strike.
                        if (j - i >= restrike_min and j + 4 < n_frames
                                and val < running_peak * 0.66
                                and float(sig[j + 4]) - val > 0.22 and trig_row[j + 3]):
                            last_active = j
                            break
                        # Hold as long as this key's own energy stays above its decay floor
                        # and is not overwhelmed by immediate +/-1 semitone bleed.
                        alive = bool(trig_row[j]) or (val >= hold_floor and float(adj_max[j]) <= val * 1.95)
                        if alive:
                            dip_count = 0
                            last_active = j + 1
                        else:
                            dip_count += 1
                            if dip_count > grace_frames:
                                break
                        j += 1
                    end_i = last_active
                    if end_i - i >= min_frames:
                        if runs and i - runs[-1][1] <= merge_gap:
                            # Bridge brief gaps on the same key when there is no strong re-strike.
                            tail_e = float(np.mean(sig[max(runs[-1][0], runs[-1][1] - 6):runs[-1][1]]))
                            head_e = float(np.mean(sig[i:min(end_i, i + 6)]))
                            if head_e <= tail_e * 1.38:
                                runs[-1][1] = end_i
                            else:
                                runs.append([i, end_i])
                        else:
                            runs.append([i, end_i])
                    i = max(j, end_i)
                else:
                    i += 1
            for start_i, end_i in runs:
                mean_amp = float(np.mean(sig[start_i:end_i]))
                peak_amp = float(np.percentile(sig[start_i:end_i], 85))
                # Drop short non-attack mid-sustain ripples that had no real onset rise.
                pre_amp = float(np.mean(sig[max(0, start_i - 12):start_i])) if start_i > 0 else 0.0
                if (end_i - start_i) / hz < 0.30 and pre_amp >= peak_amp * 0.62:
                    continue
                raw_bars.append({
                    "instrument": harm_stem,
                    "startTime": round(start_i / hz, 3),
                    "endTime": round((end_i - 1) / hz, 3),
                    "midi": float(36 + bin_idx),
                    "energy": round(0.55 * mean_amp + 0.45 * peak_amp, 4),
                    "_s": start_i,
                    "_e": end_i,
                    "_b": bin_idx,
                })

        # Track real acoustic sustain for quick re-struck attacks missed by plateaus.
        occupied_pitch = np.zeros(cn_s.shape, dtype=bool)
        occupied_onset = np.zeros(n_frames, dtype=bool)
        for bar in raw_bars:
            occupied_pitch[bar["_b"], bar["_s"]:bar["_e"]] = True
            occupied_onset[bar["_s"]] = True

        flux = librosa.onset.onset_strength(S=librosa.amplitude_to_db(cqt, ref=np.max),
                                           sr=target_sr, hop_length=hop, center=False, lag=2)
        floor = max(float(np.percentile(flux, 84 if solo else 80)), 0.48 if solo else 0.45)
        attacks, _ = find_peaks(flux, height=floor, prominence=floor * (0.85 if solo else 0.7),
                                distance=max(1, round((0.18 if solo else 0.12) * hz)))
        gap = round(hz * (0.14 if solo else 0.11))
        for index in sorted(attacks, key=lambda idx: -flux[idx]):
            if occupied_onset[max(0, index - gap):index + gap + 1].any():
                continue
            if occupied_onset[max(0, index - hz // 2):index + hz // 2].sum() >= (3 if solo else 5):
                continue
            tone = cn_s[:, index:index + max(1, round(0.09 * hz))].mean(axis=1)
            pitch = int(np.argmax(tone))
            if tone[pitch] < (0.28 if solo else 0.24) or occupied_pitch[pitch, index]:
                continue
            # Follow the actual decay tail rather than stamping a fixed 180 ms blip.
            floor_hold = max(0.12, float(tone[pitch]) * 0.36)
            end_i = min(n_frames, index + min_frames)
            max_end = min(n_frames, index + round(1.35 * hz))
            while end_i < max_end and cn_s[pitch, end_i] >= floor_hold:
                end_i += 1
            if end_i - index < max(min_frames, round(0.24 * hz)):
                continue
            occupied_onset[index] = True
            occupied_pitch[pitch, index:end_i] = True
            raw_bars.append({
                "instrument": harm_stem,
                "startTime": round(index / hz, 3),
                "endTime": round((end_i - 1) / hz, 3),
                "midi": float(36 + pitch),
                "energy": round(float(np.clip(tone[pitch], 0.28, 0.95)), 4),
                "_s": index,
                "_e": end_i,
                "_b": pitch,
            })

        # Suppress mid-sustain harmonic overtone ghosts (+12/+19/+24 semitones)
        # and weak short transient blips while keeping crisp real melodic notes.
        raw_bars.sort(key=lambda bar: bar["_s"])
        kept_bars: list[dict] = []
        for bar in raw_bars:
            b_idx, s_i, e_i, e_val = bar["_b"], bar["_s"], bar["_e"], bar["energy"]
            dur_sec = (e_i - s_i) / hz
            if dur_sec < 0.30 and e_val < (0.45 if solo else 0.52):
                continue
            if not solo and dur_sec < 0.42 and e_val < 0.46:
                continue
            ghost = False
            for interval, ratio in ((19, 0.74), (24, 0.62), (12, 0.72 if b_idx >= 40 else 0.56)):
                low_b = b_idx - interval
                if low_b < 0:
                    continue
                low_amp = float(np.mean(cn_s[low_b, s_i:e_i]))
                if low_amp < 0.22:
                    continue
                low_ringing = bool(occupied_pitch[low_b, max(0, s_i - round(0.08 * hz)):min(n_frames, s_i + 6)].any())
                if not low_ringing:
                    continue
                if interval in (19, 24) and e_val < low_amp * ratio:
                    ghost = True
                    break
                if interval == 12 and e_val < low_amp * ratio and (dur_sec < 0.42 or b_idx >= 40):
                    ghost = True
                    break
            if not ghost:
                kept_bars.append(bar)

        # Align chord tones struck together within 65 ms so piano chords land cleanly together.
        if solo and len(kept_bars) > 1:
            cluster_start = 0
            while cluster_start < len(kept_bars):
                anchor_t = kept_bars[cluster_start]["startTime"]
                cluster_end = cluster_start + 1
                while cluster_end < len(kept_bars) and kept_bars[cluster_end]["startTime"] - anchor_t <= 0.065:
                    cluster_end += 1
                if cluster_end - cluster_start >= 2:
                    for k in range(cluster_start + 1, cluster_end):
                        if kept_bars[k]["endTime"] - anchor_t >= 0.20:
                            kept_bars[k]["startTime"] = anchor_t
                cluster_start = cluster_end

        # Restore natural key-release / damper-pedal tails lost to exponential CQT
        # decay, keeping a crisp 45 ms articulation gap before any same-key re-strike.
        track_dur = n_frames / hz
        release_pad = 0.085 if solo else 0.065
        legato_gap = 0.24 if solo else 0.16
        by_midi: dict[float, list[dict]] = {}
        for bar in kept_bars:
            by_midi.setdefault(bar["midi"], []).append(bar)
        for segs in by_midi.values():
            segs.sort(key=lambda item: item["startTime"])
            for idx_s, bar in enumerate(segs):
                next_bar = segs[idx_s + 1] if idx_s + 1 < len(segs) else None
                limit = next_bar["startTime"] - 0.045 if next_bar is not None else track_dur
                target_end = bar["endTime"] + release_pad
                if next_bar is not None and 0 < next_bar["startTime"] - bar["endTime"] <= legato_gap:
                    target_end = max(target_end, limit)
                if limit > bar["endTime"]:
                    bar["endTime"] = round(min(target_end, limit), 3)

        for bar in kept_bars:
            harmony_bars.append({
                "instrument": bar["instrument"],
                "startTime": bar["startTime"],
                "endTime": bar["endTime"],
                "midi": bar["midi"],
                "energy": bar["energy"],
            })
        harmony_bars.sort(key=lambda bar: bar["startTime"])

    return contours, harmony_bars


LYRICS_VERSION = 5
LYRIC_MIN_RELIABILITY = 0.76
_LRC_TIME = re.compile(r"\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]")


def _lrc_time(minutes: str, seconds: str) -> float:
    return int(minutes) * 60 + float(seconds.replace(":", "."))


def parse_lrc(text: str, duration: float) -> list[dict]:
    """Handle synchronized lines, repeated timestamps, offsets and enhanced word tags."""
    offset = re.search(r"\[offset:\s*([+-]?\d+)\s*\]", text, re.I)
    shift = int(offset[1]) / 1000 if offset else 0
    lines = {}
    for line in text.lstrip("\ufeff").splitlines():
        stamps = _LRC_TIME.findall(line)
        body = _LRC_TIME.sub("", line).strip()
        for stamp in stamps:
            start = max(0, _lrc_time(*stamp) + shift)
            if start < duration and not lines.get(start):
                lines[start] = body
    words = []
    starts = sorted(lines)
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else duration
        body = lines[start]
        if not body or end <= start:
            continue
        tags = list(re.finditer(r"<(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)>", body))
        # Preserve enhanced LRC timing. For line-only files apportion the line
        # among readable tokens by character count, without filling long breaks.
        anchors = [(start, 0)]
        for tag in tags:
            anchors.append((max(start, min(end, _lrc_time(*tag.groups()) + shift)), tag.end()))
        for j, (begin, pos) in enumerate(anchors):
            stop = anchors[j + 1][0] if j + 1 < len(anchors) else end
            fragment = body[pos:tags[j].start() if j < len(tags) else None].strip()
            tokens = re.findall(r"[\u3040-\u9fff]{1,4}|[^\s\u3040-\u9fff]+", fragment)
            if not tokens or stop <= begin:
                continue
            weights = [max(2, len(token)) for token in tokens]
            total = sum(weights)
            if not tags:
                stop = min(stop, begin + max(1.6, 0.24 * total))
            elapsed = 0
            for token, weight in zip(tokens, weights):
                a = begin + (stop - begin) * elapsed / total
                elapsed += weight
                b = begin + (stop - begin) * elapsed / total
                words.append({"text": token, "startTime": round(a, 3), "endTime": round(b, 3), "confidence": 1.0})
    return words


def _lyric_sidecar(job_dir: Path, filename: str, explicit: Path | None) -> Path | None:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Missing lyrics file: {explicit}")
        return explicit
    name = Path(filename).name
    matching = Path(name).with_suffix(".lrc").name if name else ""
    candidates = [job_dir / s for s in (matching, "original.lrc", "input.lrc", "vocals.lrc") if s]
    if matching:
        source = Path(filename)
        if source.is_absolute() and source.is_file():
            candidates.append(source.with_suffix(".lrc"))
        # Check the original import location only when the matching audio is present.
        parent = job_dir.parent
        for folder in (parent, *sorted(parent.glob("incoming*")), *sorted((parent / "imports").glob("*"))):
            if (folder / name).is_file():
                candidates.append(folder / matching)
    return next((p for p in candidates if p.is_file()), None)


def filter_lyric_words(raw: list[dict], envelope: list[float], hz: int = 100) -> tuple[list[dict], float, dict]:
    """Score the unfiltered recognition, not just the most certain surviving words."""
    env = np.asarray(envelope, dtype=float)
    if not len(env) or not raw:
        return [], 0.0, {}
    active = env > max(1e-5, np.percentile(env, 95) * 0.075)
    covered = np.zeros(len(env), dtype=bool)
    times = Counter(round(w["startTime"], 2) for w in raw)
    probabilities = [float(w.get("confidence", 0)) for w in raw]
    words, aligned = [], 0
    # Runs of identical short phrases are a common decoder failure during rests.
    tokens = [re.sub(r"\W+", "", w["text"]).casefold() for w in raw]
    phantom = set()
    for size in range(1, 7):
        repeats = 5 if size == 1 else 3
        for i in range(len(tokens) - size * repeats + 1):
            sequence = tokens[i:i + size]
            if sequence * repeats == tokens[i:i + size * repeats]:
                phantom.update(range(i + size, i + size * repeats))
    for i, w in enumerate(raw):
        a, b = w["startTime"], w["endTime"]
        left, right = max(0, round(a * hz)), min(len(env), round(b * hz))
        if right <= left or b - a < 0.035:
            continue
        voiced = np.flatnonzero(active[left:right])
        if len(voiced) < 0.18 * (right - left):
            continue
        aligned += 1
        if (times[round(a, 2)] >= 3 or i in phantom or probabilities[i] < 0.35 or not tokens[i]
                or w.get("noSpeech", 0) > 0.80 or w.get("compression", 0) > 2.6):
            continue
        start = (left + int(voiced[0])) / hz
        end = min(b, (left + int(voiced[-1]) + 1) / hz)
        if end - start < 0.035 or (words and start <= words[-1]["startTime"]):
            continue
        covered[round(start * hz):round(end * hz)] = True
        words.append({"text": w["text"].strip(), "startTime": round(start, 3),
                      "endTime": round(end, 3), "confidence": round(probabilities[i], 3)})
    median = float(np.median(probabilities))
    survival = len(words) / len(raw)
    alignment = aligned / len(raw)
    coverage = np.count_nonzero(active & covered) / max(1, np.count_nonzero(active))
    reliability = (0.50 * median + 0.30 * survival + 0.20 * alignment) * min(1, coverage / 0.50)
    metrics = {"medianProbability": round(median, 3), "survivingShare": round(survival, 3),
               "alignment": round(alignment, 3), "coverage": round(coverage, 3),
               "stackedWords": sum(n for n in times.values() if n >= 3), "repeatedWords": len(phantom)}
    return words, round(reliability, 3), metrics


_WHISPER_MODELS_CACHE: list[tuple[str, str]] | None = None


def _whisper_models() -> list[tuple[str, str]]:
    """Prefer complete local snapshots. Stay offline unless a Hub route is configured."""
    global _WHISPER_MODELS_CACHE
    if _WHISPER_MODELS_CACHE is not None:
        return list(_WHISPER_MODELS_CACHE)
    try:
        from faster_whisper.utils import download_model
        from huggingface_hub import constants
    except (ImportError, OSError):
        return []
    models = []
    for name in ("large-v3-turbo", "medium", "small", "base"):
        try:
            folder = Path(download_model(name, local_files_only=True))
            if all((folder / f).is_file() for f in ("config.json", "model.bin", "tokenizer.json")):
                models.append((name, str(folder)))
        except (OSError, ValueError):
            continue
    if (not models or models[0][0] == "base") and not constants.HF_HUB_OFFLINE and any(
        os.environ.get(name) for name in ("HF_ENDPOINT", "HTTPS_PROXY", "ALL_PROXY")
    ):
        try:
            models.insert(0, ("small", download_model("small")))
        except Exception:
            pass
    _WHISPER_MODELS_CACHE = list(models)
    return models


def _ensure_windows_cublas() -> None:
    if os.name != "nt":
        return
    import ctypes
    import sys
    torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
    if torch_lib.is_dir():
        try:
            with os.add_dll_directory(str(torch_lib)):
                for dll in torch_lib.glob("cublas64_*.dll"):
                    ctypes.WinDLL(str(dll))
        except OSError:
            pass


_SUPPORTED_AUTO_LYRIC_LANGS = frozenset(("en", "zh", "ja"))
_FAST_BASE_LANGS = frozenset(("en",))
# Pure-ASCII escape for a Simplified Mandarin Whisper prompt (keeps check_english.py 100% ASCII).
_ZH_SIMPLIFIED_PROMPT = "\u4ee5\u4e0b\u662f\u666e\u901a\u8bdd\u7b80\u4f53\u4e2d\u6587\u6b4c\u8bcd\u3002"


def _allowed_auto_lyric_langs() -> frozenset[str] | None:
    """Return allowed v1 auto-lyric language codes (default: en, zh, ja; 'all' disables gating)."""
    raw = os.environ.get("MUSICSCOPE_LYRIC_LANGS", "").strip().lower()
    if not raw:
        return _SUPPORTED_AUTO_LYRIC_LANGS
    if raw in ("all", "*"):
        return None
    codes = frozenset(tok.strip() for tok in raw.split(",") if tok.strip())
    return codes or _SUPPORTED_AUTO_LYRIC_LANGS


def preload_whisper_cuda(*, prefer_fast_base: bool = False) -> tuple | None:
    """Preload a local WhisperModel on CUDA FP16 so Stage 2 starts with 0s load delay."""
    try:
        import ctranslate2
        from faster_whisper import WhisperModel
        if ctranslate2.get_cuda_device_count() <= 0:
            return None
        _ensure_windows_cublas()
        models = _whisper_models()
        if not models:
            return None
        chosen = models[0]
        if prefer_fast_base:
            base_match = next((m for m in models if m[0] == "base"), None)
            if base_match is not None:
                chosen = base_match
        name, folder = chosen
        model = WhisperModel(folder, device="cuda", compute_type="float16", cpu_threads=2, local_files_only=True)
        try:
            # Prime CTranslate2 CUDA/cuBLAS context while Stage 1 htdemucs runs batches 1..4.
            model.detect_language(audio=np.zeros(16000, dtype=np.float32))
        except Exception:
            pass
        return model, name, "cuda"
    except Exception:
        return None


def _recognize_vocals(
    path: Path | None,
    models: list[tuple[str, str]],
    envelope: list[float],
    hz: int,
    *,
    vocal_audio: tuple[np.ndarray, int] | None = None,
    preloaded_whisper: tuple | None = None,
    whisper_cache: dict[str, tuple] | None = None,
    gpu_ready_event: threading.Event | None = None,
) -> tuple:
    """Run batched CUDA Whisper first with vocal-envelope clip chunking and clean fallback."""
    import ctranslate2
    from faster_whisper import WhisperModel
    from scipy.ndimage import binary_dilation, uniform_filter1d
    from scipy.signal import resample_poly
    try:
        from faster_whisper import BatchedInferencePipeline
    except ImportError:
        BatchedInferencePipeline = None

    def _build_vocal_clips(env_vals: list[float], rate_hz: int, max_chunk: float = 29.0) -> list[dict[str, float]]:
        e = np.asarray(env_vals, dtype=np.float32)
        if not len(e):
            return []
        dur = len(e) / rate_hz
        thr = max(1e-5, float(np.percentile(e, 95)) * 0.06)
        pad_steps = max(1, int(round(0.50 * rate_hz)))
        act = binary_dilation(e > thr, iterations=pad_steps)
        idx = np.flatnonzero(act)
        if not len(idx):
            return []
        splits = np.flatnonzero(np.diff(idx) > 1) + 1
        clips: list[dict[str, float]] = []
        for run in np.split(idx, splits):
            s = float(run[0]) / rate_hz
            en = min(dur, float(run[-1] + 1) / rate_hz)
            cur = s
            while cur < en:
                if en - cur <= max_chunk:
                    nxt = en
                else:
                    # Prefer splitting at a local energy dip in [cur+22s, cur+max_chunk] so words are rarely bisected.
                    lo = min(len(e) - 1, int(round((cur + max(10.0, max_chunk - 7.0)) * rate_hz)))
                    hi = min(len(e), int(round((cur + max_chunk) * rate_hz)))
                    if hi > lo + 10:
                        dip = lo + int(np.argmin(e[lo:hi]))
                        nxt = max(cur + 5.0, min(en, dip / rate_hz))
                    else:
                        nxt = min(en, cur + max_chunk)
                if nxt - cur >= 0.35:
                    clips.append({"start": round(cur, 3), "end": round(nxt, 3)})
                cur = nxt
        return clips

    if vocal_audio is not None:
        v_arr, v_sr = vocal_audio
        mono = v_arr.mean(axis=1) if v_arr.ndim == 2 else v_arr
        if v_sr == 16000:
            audio = mono.astype(np.float32, copy=False)
        else:
            g = math.gcd(int(v_sr), 16000)
            audio = resample_poly(mono, 16000 // g, int(v_sr) // g).astype(np.float32, copy=False)
    else:
        assert path is not None
        data, v_sr = sf.read(str(path), always_2d=True, dtype="float32")
        mono = data.mean(axis=1)
        if v_sr == 16000:
            audio = mono.astype(np.float32, copy=False)
        else:
            g = math.gcd(int(v_sr), 16000)
            audio = resample_poly(mono, 16000 // g, int(v_sr) // g).astype(np.float32, copy=False)

    # Long piano intros and instrumental breaks are poor language samples.
    span = min(len(envelope), 30 * hz)
    centers = uniform_filter1d(np.asarray(envelope, dtype=float), size=max(1, span), mode="constant")
    offset = max(0, min(len(envelope) - span, int(centers.argmax()) - span // 2))
    probe = audio[round(offset * 16000 / hz):round((offset + span) * 16000 / hz)]

    allowed_langs = _allowed_auto_lyric_langs()

    def _run_model(model: object, name: str, device: str, known_lang: tuple[str, float] | None = None) -> tuple:
        if known_lang is not None:
            language, probability = known_lang
        else:
            language, probability, _ = model.detect_language(audio=probe)
        if allowed_langs is not None and language not in allowed_langs:
            return [], name, device, language, round(float(probability), 3)
        prompt_kw = {"initial_prompt": _ZH_SIMPLIFIED_PROMPT} if language == "zh" else {}
        segments = None
        if device == "cuda" and BatchedInferencePipeline is not None:
            try:
                clips = _build_vocal_clips(envelope, hz)
                if not clips:
                    return [], name, device, language, round(float(probability), 3)
                batched = BatchedInferencePipeline(model=model)
                segments, _ = batched.transcribe(
                    audio, batch_size=32, language=language, word_timestamps=True, beam_size=1,
                    vad_filter=False, clip_timestamps=clips,
                    condition_on_previous_text=False, no_speech_threshold=0.75, temperature=0.0,
                    repetition_penalty=1.1, no_repeat_ngram_size=3, **prompt_kw,
                )
            except Exception:
                segments = None
        if segments is None:
            segments, _ = model.transcribe(
                audio, language=language, word_timestamps=True, vad_filter=False, beam_size=1 if device == "cuda" else 5,
                condition_on_previous_text=False, no_speech_threshold=0.75, temperature=0.0,
                repetition_penalty=1.1, no_repeat_ngram_size=3, **prompt_kw,
            )
        raw = [{"text": w.word.strip(), "startTime": float(w.start), "endTime": float(w.end),
                "confidence": float(w.probability), "noSpeech": seg.no_speech_prob,
                "compression": seg.compression_ratio}
               for seg in segments for w in (seg.words or []) if w.word.strip()]
        return raw, name, device, language, round(float(probability), 3)

    if gpu_ready_event is not None:
        # Let quick beat_this CUDA inference finish first so chords start immediately instead of queueing behind Whisper.
        gpu_ready_event.wait(timeout=4.0)

    known_fallback_lang: tuple[str, float] | None = None
    if preloaded_whisper is not None:
        pre_model, pre_name, pre_device = preloaded_whisper
        if whisper_cache is not None and pre_name not in whisper_cache:
            whisper_cache[pre_name] = preloaded_whisper
        try:
            # Fast adaptive guard: when preloaded with 'base', upgrade to 'small' automatically for ZH/JA!
            if pre_name == "base" and any(m[0] != "base" for m in models):
                det_lang, det_prob, _ = pre_model.detect_language(audio=probe)
                det_prob_f = float(det_prob)
                if allowed_langs is not None and det_lang not in allowed_langs:
                    if det_prob_f >= 0.70:
                        return [], pre_name, pre_device, det_lang, round(det_prob_f, 3)
                    # Low-confidence non-v1 guess from base: let small re-detect language once.
                    known_fallback_lang = None
                else:
                    known_fallback_lang = (det_lang, det_prob_f)
                    if det_lang in _FAST_BASE_LANGS:
                        raw, m_used, dev_used, lang_u, prob_u = _run_model(
                            pre_model, pre_name, pre_device, known_lang=known_fallback_lang,
                        )
                        _, quick_score, _ = filter_lyric_words(raw, envelope, hz)
                        if quick_score >= 0.80 and len(raw) >= 12:
                            return raw, m_used, dev_used, lang_u, prob_u
                # Fall through to higher-accuracy model (e.g. small) for ZH/JA or low-confidence base pass.
            else:
                return _run_model(pre_model, pre_name, pre_device)
        except Exception:
            pass

    if whisper_cache is not None:
        for name, _ in models:
            if preloaded_whisper is not None and name == preloaded_whisper[1]:
                continue
            cached_entry = whisper_cache.get(name)
            if cached_entry is not None:
                try:
                    c_model, c_name, c_dev = cached_entry
                    return _run_model(c_model, c_name, c_dev, known_lang=known_fallback_lang)
                except Exception:
                    continue

    try:
        cuda = ctranslate2.get_cuda_device_count() > 0
    except RuntimeError:
        cuda = False
    if cuda:
        _ensure_windows_cublas()
    backends = [("cuda", "float16"), ("cpu", "int8")] if cuda else [("cpu", "int8")]
    for device, precision in backends:
        for name, folder in models:
            if preloaded_whisper is not None and name == preloaded_whisper[1] and device == preloaded_whisper[2]:
                continue
            model = None
            keep_cached = False
            try:
                model = WhisperModel(folder, device=device, compute_type=precision, cpu_threads=2, local_files_only=True)
                if whisper_cache is not None and device == "cuda":
                    whisper_cache[name] = (model, name, device)
                    keep_cached = True
                return _run_model(model, name, device, known_lang=known_fallback_lang)
            except Exception:
                if keep_cached and whisper_cache is not None:
                    whisper_cache.pop(name, None)
                continue
            finally:
                if not keep_cached:
                    del model
    raise RuntimeError("No usable local speech recognition backend.")


def compute_lyric_words(job_dir: Path, vocal_envelope: list[float] | None = None, hz: int = 100,
                        *, stem_stats: dict | None = None, lyrics_path: Path | None = None,
                        filename: str = "",
                        vocal_audio: tuple[np.ndarray, int] | None = None,
                        preloaded_whisper: tuple | None = None,
                        whisper_cache: dict[str, tuple] | None = None,
                        gpu_ready_event: threading.Event | None = None) -> dict:
    """Resolve a trusted sidecar or filtered ASR. A failed recognition never blocks export."""
    cache_path = job_dir / "lyrics_words.json"
    if stem_stats is None or vocal_envelope is None:
        envelopes, _, stem_stats = analyze_stems(job_dir, hz)
        vocal_envelope = envelopes.get("vocals", [])
    vocal = stem_stats.get("vocals", {})
    path = _find_stem_audio(job_dir, "vocals")
    empty = {"version": LYRICS_VERSION, "source": "none", "model": None, "reliability": 0.0,
             "words": [], "fallbackToCrystals": False}

    def save(result: dict) -> dict:
        try:
            cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass
        return result

    # Never read a legacy cache, look up sidecars or initialize Whisper for a dead vocal stem.
    if not vocal.get("active") or vocal.get("relRms", 0) < MIN_REL_RMS or not vocal_envelope:
        return save(empty)
    if not filename and (job_dir / "result.json").is_file():
        filename = json.loads((job_dir / "result.json").read_text(encoding="utf-8")).get("filename", "")
    sidecar = _lyric_sidecar(job_dir, filename, lyrics_path)
    if sidecar:
        content = sidecar.read_bytes()
        encoding = "utf-16" if content.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        try:
            words = parse_lrc(content.decode(encoding), len(vocal_envelope) / hz)
        except UnicodeDecodeError:
            words = []
        if words:
            return save({**empty, "source": "lrc", "reliability": 1.0, "words": words})
        if lyrics_path:
            raise ValueError("The selected LRC has no timed lyrics inside the song.")
    if not path and vocal_audio is None:
        return save(empty)
    stamp = [path.name, path.stat().st_size, path.stat().st_mtime_ns, hz] if path is not None else None
    models = _whisper_models()
    if stamp is not None:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (isinstance(cached, dict) and cached.get("version") == LYRICS_VERSION
                    and cached.get("stamp") == stamp and cached.get("source") == "whisper"
                    and isinstance(cached.get("words"), list) and isinstance(cached.get("reliability"), (int, float))
                    and cached.get("fallbackToCrystals") == (not cached["words"])
                    and (not cached["words"] or cached["reliability"] >= LYRIC_MIN_RELIABILITY)
                    and (not models or cached.get("model") == models[0][0])):
                return cached
        except (OSError, ValueError):
            pass
    if not models:
        return save({**empty, "fallbackToCrystals": True})
    try:
        raw, model, device, language, probability = _recognize_vocals(
            path, models, vocal_envelope, hz,
            vocal_audio=vocal_audio,
            preloaded_whisper=preloaded_whisper,
            whisper_cache=whisper_cache,
            gpu_ready_event=gpu_ready_event,
        )
    except (ImportError, RuntimeError, OSError):
        return save({**empty, "fallbackToCrystals": True})
    kept, score, metrics = filter_lyric_words(raw, vocal_envelope, hz)
    fallback = score < LYRIC_MIN_RELIABILITY or len(kept) < 3
    out = {"version": LYRICS_VERSION, "source": "whisper", "model": model, "device": device,
           "language": language, "languageProbability": probability, "reliability": score,
           "metrics": metrics, "fallbackToCrystals": fallback,
           "words": [] if fallback else kept}
    if stamp is not None:
        out["stamp"] = stamp
        return save(out)
    return out


_BUNDLE_RAM_CACHE: tuple[tuple[int, int, int, int], str] | None = None


def bundle_stage_renderer() -> str:
    global _BUNDLE_RAM_CACHE
    src_dir = ROOT / "frontend" / "src"
    scene_ts = src_dir / "stageScene.ts"
    canvas_ts = src_dir / "stageCanvasRenderer.ts"
    cache_file: Path | None = None
    stamp_key: tuple[int, int, int, int] | None = None
    try:
        s1 = scene_ts.stat()
        s2 = canvas_ts.stat()
        stamp_key = (s1.st_size, s1.st_mtime_ns, s2.st_size, s2.st_mtime_ns)
        if _BUNDLE_RAM_CACHE is not None and _BUNDLE_RAM_CACHE[0] == stamp_key:
            return _BUNDLE_RAM_CACHE[1]
        cache_dir = Path(tempfile.gettempdir()) / "musicscope_stage_bundle_v1"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"bundle_{s1.st_size}_{s1.st_mtime_ns}_{s2.st_size}_{s2.st_mtime_ns}.js"
        if cache_file.is_file():
            text = cache_file.read_text(encoding="utf-8")
            _BUNDLE_RAM_CACHE = (stamp_key, text)
            return text
    except OSError:
        cache_file = None

    esbuild = find_esbuild_executable()
    entry_code = """
import { buildStageScene, buildStageAtmosphere, buildLoopPreview, findBestHighlightWindow, planDeconstruction } from './stageScene.ts';
import { prepareRoomAssets, renderStageCanvasFrame } from './stageCanvasRenderer.ts';
globalThis.MusicScopeStage = { buildStageScene, buildStageAtmosphere, buildLoopPreview, findBestHighlightWindow, planDeconstruction, prepareRoomAssets, renderStageCanvasFrame };
"""
    proc = subprocess.run(
        [esbuild, "--loader=ts", "--bundle", "--format=iife", "--platform=browser", "--target=es2022"],
        cwd=str(src_dir),
        input=entry_code,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    if cache_file is not None:
        try:
            tmp_bundle = cache_file.with_suffix(".tmp")
            tmp_bundle.write_text(proc.stdout, encoding="utf-8")
            os.replace(tmp_bundle, cache_file)
        except OSError:
            pass
    return proc.stdout


WORKER_JS = """
importScripts('/bundle.js');
self.onmessage = async (ev) => {
  const { shardId, frameStart, frameEnd, cfg, scene, loop, start, highlight, masks, webEncCfg, artwork, prebakedRoom } = ev.data;
  try {
    const canvas = new OffscreenCanvas(cfg.width, cfg.height);
    const ctx = canvas.getContext('2d', { alpha: false });
    const { buildLoopPreview, renderStageCanvasFrame } = globalThis.MusicScopeStage;
    const loopDuration = loop ? loop.samplesPerStage / loop.sampleRate : 0;
    const hookDuration = loop ? loop.hookSamples / loop.sampleRate : 0;
    const stages = masks.map((options, index) => ({
      scene: cfg.combined && index === masks.length - 1 ? scene :
        buildLoopPreview(scene, loop.start, loop.end, masks.length - 1 - index),
      options: { ...options, deconstructFullMix: index === masks.length - 1 },
    }));
    const transition = loop?.handoffSamples ? new OffscreenCanvas(cfg.width, cfg.height) : null;
    const mixCtx = transition ? transition.getContext('2d', { alpha: false }) : null;

    const drawFrame = (frame) => {
      const elapsed = frame / cfg.fps;
      const options = {
        mode: cfg.mode, style: cfg.style, artwork: artwork ?? undefined,
        prebakedRoom: prebakedRoom ?? undefined, displayTime: elapsed,
        showcaseDrop: highlight?.dropTime,
      };
      if (loop && frame * loop.sampleRate < loop.hookSamples * cfg.fps) {
        const index = Math.floor(frame * loop.sampleRate / (cfg.fps * loop.samplesPerStage));
        const local = Math.max(0, elapsed - index * loopDuration);
        const stage = stages[index];
        renderStageCanvasFrame(ctx, stage.scene, loop.start + local, cfg.width, cfg.height,
                               { ...options, ...stage.options, deconstructElapsed: local });
        return;
      }
      const local = Math.max(0, elapsed - hookDuration);
      const mixTime = (loop?.highlightStart ?? start) + local;
      if (transition && local * loop.sampleRate < loop.handoffSamples) {
        const phase = local * loop.sampleRate / loop.handoffSamples;
        const visibility = Math.cos(Math.PI * phase);
        const outgoing = stages[stages.length - 1];
        renderStageCanvasFrame(ctx, scene, loop.end + local, cfg.width, cfg.height,
          { ...options, ...outgoing.options, deconstructElapsed: loopDuration + local,
            handoffPhase: phase, handoffVisibility: Math.max(0, visibility) });
        renderStageCanvasFrame(mixCtx, scene, mixTime, cfg.width, cfg.height,
          { ...options, handoffPhase: phase, handoffVisibility: Math.max(0, -visibility) });
        ctx.save();
        ctx.globalAlpha = 0.5 - 0.5 * Math.cos(Math.PI * phase);
        ctx.drawImage(transition, 0, 0);
        ctx.restore();
      } else {
        renderStageCanvasFrame(ctx, scene, mixTime, cfg.width, cfg.height, options);
      }
    };

    const post = async (path, body) => {
      for (let attempt = 0; attempt < 4; attempt += 1) {
        try {
          const response = await fetch(path, { method: 'POST', body: body ?? '' });
          if (!response.ok) throw new Error(path + ': ' + await response.text());
          return response;
        } catch (err) {
          if (attempt < 3 && err && err.name === 'TypeError') {
            await new Promise((r) => setTimeout(r, 40 * (attempt + 1)));
            continue;
          }
          throw err;
        }
      }
    };

    const encodedChunks = [];
    let encodedBytes = 0;
    let encError = null;
    let framesEncoded = 0;
    let dequeueResolve = null;
    const enc = new VideoEncoder({
      output: (chunk) => {
        const buf = new Uint8Array(chunk.byteLength);
        chunk.copyTo(buf);
        encodedChunks.push(buf);
        encodedBytes += buf.byteLength;
        framesEncoded += 1;
      },
      error: (err) => {
        encError = err;
        if (dequeueResolve) { const r = dequeueResolve; dequeueResolve = null; r(); }
      },
    });
    enc.ondequeue = () => {
      if (dequeueResolve && enc.encodeQueueSize < 20) {
        const r = dequeueResolve;
        dequeueResolve = null;
        r();
      }
    };
    enc.configure(webEncCfg);
    const frameUs = 1_000_000 / cfg.fps;
    const gop = Math.max(cfg.fps * 2, cfg.fps * 8);
    let flushInflight = Promise.resolve();

    const shipEncoded = async () => {
      if (encodedChunks.length === 0) return;
      const merged = new Uint8Array(encodedBytes);
      let off = 0;
      for (const part of encodedChunks) {
        merged.set(part, off);
        off += part.byteLength;
      }
      const count = framesEncoded;
      encodedChunks.length = 0;
      encodedBytes = 0;
      framesEncoded = 0;
      const prev = flushInflight;
      await prev;
      flushInflight = post('/h264?shard=' + shardId + '&frames=' + count, merged);
    };

    for (let frame = frameStart; frame < frameEnd; frame += 1) {
      if (encError) throw encError;
      drawFrame(frame);
      const localIdx = frame - frameStart;
      const vf = new VideoFrame(canvas, {
        timestamp: Math.round(localIdx * frameUs),
        duration: Math.round(frameUs),
      });
      enc.encode(vf, { keyFrame: localIdx === 0 || (localIdx % gop === 0) });
      vf.close();
      while (enc.encodeQueueSize >= 20) {
        await new Promise((r) => { dequeueResolve = r; });
        if (encError) throw encError;
      }
      if (encodedBytes >= 4 * 1024 * 1024) {
        await shipEncoded();
      }
    }
    await enc.flush();
    if (encError) throw encError;
    enc.close();
    if (artwork && artwork.close) artwork.close();
    if (prebakedRoom) {
      if (prebakedRoom.wash && prebakedRoom.wash.close) prebakedRoom.wash.close();
      if (prebakedRoom.vignette && prebakedRoom.vignette.close) prebakedRoom.vignette.close();
      if (prebakedRoom.sheen && prebakedRoom.sheen.close) prebakedRoom.sheen.close();
      if (prebakedRoom.record && prebakedRoom.record.close) prebakedRoom.record.close();
    }
    await shipEncoded();
    await flushInflight;
    await post('/done?shard=' + shardId);
    self.postMessage({ ok: true, shardId });
  } catch (err) {
    self.postMessage({ error: String(err && err.stack ? err.stack : err), shardId });
  }
};
"""


DRIVER_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>MusicScope Stage Renderer</title>
  <style>
    html, body { margin: 0; padding: 0; background: #04050a; overflow: hidden; }
    canvas { display: block; }
  </style>
</head>
<body>
  <canvas id="stage"></canvas>
  <script src="/bundle.js"></script>
  <script>
    (async () => {
      try {
        const params = new URLSearchParams(window.location.search);
        const shardId = Number(params.get('shard') ?? '0');
        const prewarmWorkersCount = Number(params.get('prewarm') ?? '0');
        const prewarmArt = params.get('art') === '1';
        let prewarmPool = [];
        let preArtwork = null;
        let prePixels = null;
        let preArtW = 0;
        let preArtH = 0;
        if (shardId === 0 && prewarmWorkersCount > 1 && typeof Worker !== 'undefined') {
          prewarmPool = Array.from({ length: prewarmWorkersCount }, () => new Worker('/worker.js'));
        }
        if (prewarmArt) {
          try {
            const img = new Image();
            img.src = '/bg-image';
            await img.decode();
            if (img.naturalWidth && img.naturalHeight) {
              const sample = document.createElement('canvas');
              sample.width = 48;
              sample.height = 48;
              const sampleCtx = sample.getContext('2d', { willReadFrequently: true });
              sampleCtx.drawImage(img, 0, 0, sample.width, sample.height);
              prePixels = sampleCtx.getImageData(0, 0, sample.width, sample.height).data;
              preArtwork = img;
              preArtW = img.naturalWidth;
              preArtH = img.naturalHeight;
            }
          } catch (_) {}
        }
        const cfg = await fetch('/config.json').then((r) => r.json());
        const canvas = document.getElementById('stage');
        canvas.width = cfg.width;
        canvas.height = cfg.height;
        const ctx = canvas.getContext('2d', { alpha: false, willReadFrequently: true });

        const { buildStageScene, buildStageAtmosphere, buildLoopPreview, findBestHighlightWindow,
                planDeconstruction, prepareRoomAssets, renderStageCanvasFrame } = window.MusicScopeStage;
        const scene = buildStageScene(cfg.result, cfg.envelopes, cfg.envelopeHz, cfg.style,
                                      cfg.melodies, cfg.harmonyBars, cfg.lyrics, cfg.theory,
                                      cfg.stemStats, cfg.multiInstruments);
        let artwork = null;
        let pixels = null;
        const artworkInfo = { source: cfg.artworkSource, width: 0, height: 0, vinylMode: cfg.bgVinyl };
        if (artworkInfo.source !== 'none') {
          if (preArtwork && artworkInfo.source === 'embedded') {
            artwork = preArtwork;
            pixels = prePixels;
            artworkInfo.width = preArtW;
            artworkInfo.height = preArtH;
          } else {
            try {
              const image = new Image();
              image.src = '/bg-image';
              await image.decode();
              if (!image.naturalWidth || !image.naturalHeight) throw new Error('Image has no dimensions');
              const sample = document.createElement('canvas');
              sample.width = 48;
              sample.height = 48;
              const sampleCtx = sample.getContext('2d', { willReadFrequently: true });
              sampleCtx.drawImage(image, 0, 0, sample.width, sample.height);
              pixels = sampleCtx.getImageData(0, 0, sample.width, sample.height).data;
              artwork = image;
              artworkInfo.width = image.naturalWidth;
              artworkInfo.height = image.naturalHeight;
            } catch (err) {
              if (artworkInfo.source === 'custom') throw new Error('Unable to decode custom background image: ' + err);
              artworkInfo.source = 'none';
            }
          }
        }
        scene.atmosphere = buildStageAtmosphere(pixels, artworkInfo.width, artworkInfo.height,
          artworkInfo.source === 'embedded', cfg.bgVinyl, scene.style);
        const post = async (path, body) => {
          for (let attempt = 0; attempt < 4; attempt += 1) {
            try {
              const response = await fetch(path, { method: 'POST', body: body ?? '' });
              if (!response.ok) throw new Error(path + ': ' + await response.text());
              return response;
            } catch (err) {
              if (attempt < 3 && err && err.name === 'TypeError') {
                await new Promise((r) => setTimeout(r, 40 * (attempt + 1)));
                continue;
              }
              throw err;
            }
          }
        };

        const { selection, stages: masks } = cfg.layered ? planDeconstruction(scene, cfg.deconstructBars)
          : { selection: null, stages: [] };
        const includeMix = cfg.combined || !selection;
        const autoDuration = cfg.autoHighlight || (cfg.layered ? 20 : 0);
        const highlight = includeMix && autoDuration ? findBestHighlightWindow(scene, autoDuration) : null;
        const start = highlight?.start ?? (selection?.start ?? cfg.start);
        const duration = highlight ? highlight.end - start : selection ? selection.end - start :
          Math.max(0.5, Math.min(cfg.duration, scene.duration - start));
        const dropTime = highlight?.dropTime ?? scene.dropTimes.find(d => d >= start && d <= start + duration)
          ?? start + duration * 0.5;
        let plan;
        if (shardId === 0) {
          const started = await post('/start', JSON.stringify({
            detectedStyle: scene.detectedStyleId, activeStyle: scene.style.id,
            start, duration, dropTime, selection, activeLanes: scene.activeLanes, harmonyLabel: scene.harmonyLabel,
            detectedInstruments: scene.detectedInstruments,
            artwork: artworkInfo, atmosphere: scene.atmosphere,
            banners: masks.map(stage => stage.deconstructBanner), loopLanes: masks.at(-1)?.activeLanes ?? [],
            audioStageStems: masks.length >= 2 && masks.every(stage => Array.isArray(stage.activeAudioStems))
              ? masks.map(stage => stage.activeAudioStems) : null,
            cues: includeMix ? scene.arrangementCues.filter(c => c.time + 2.4 > start && c.time < start + duration) : [],
          }));
          plan = await started.json();
        } else {
          plan = await fetch('/plan.json?shard=' + shardId).then((r) => r.json());
        }
        const { totalFrames, loop, frameStart = 0, frameEnd = totalFrames } = plan;
        const loopDuration = loop ? loop.samplesPerStage / loop.sampleRate : 0;
        const hookDuration = loop ? loop.hookSamples / loop.sampleRate : 0;
        const stages = masks.map((options, index) => ({
          scene: cfg.combined && index === masks.length - 1 ? scene :
            buildLoopPreview(scene, loop.start, loop.end, masks.length - 1 - index),
          options: { ...options, deconstructFullMix: index === masks.length - 1 },
        }));
        const transition = loop?.handoffSamples ? canvas.cloneNode(false) : null;
        const mixCtx = transition?.getContext('2d', { alpha: false });
        const drawFrame = (frame, style = cfg.style) => {
          const elapsed = frame / cfg.fps;
          const options = {
            mode: cfg.mode, style, artwork: artwork ?? undefined, displayTime: elapsed,
            showcaseDrop: highlight?.dropTime,
          };
          // Compare integer products. Each downbeat is quantized to video only
          // once, and no rounding error accumulates across layers.
          if (loop && frame * loop.sampleRate < loop.hookSamples * cfg.fps) {
            const index = Math.floor(frame * loop.sampleRate / (cfg.fps * loop.samplesPerStage));
            const local = Math.max(0, elapsed - index * loopDuration);
            const stage = stages[index];
            renderStageCanvasFrame(ctx, stage.scene, loop.start + local, cfg.width, cfg.height,
                                   { ...options, ...stage.options, deconstructElapsed: local });
            return;
          }
          const local = Math.max(0, elapsed - hookDuration);
          const mixTime = (loop?.highlightStart ?? start) + local;
          if (transition && local * loop.sampleRate < loop.handoffSamples) {
            const phase = local * loop.sampleRate / loop.handoffSamples;
            const visibility = Math.cos(Math.PI * phase);
            const outgoing = stages[stages.length - 1];
            renderStageCanvasFrame(ctx, scene, loop.end + local, cfg.width, cfg.height,
              { ...options, ...outgoing.options, deconstructElapsed: loopDuration + local,
                handoffPhase: phase, handoffVisibility: Math.max(0, visibility) });
            renderStageCanvasFrame(mixCtx, scene, mixTime, cfg.width, cfg.height,
              { ...options, handoffPhase: phase, handoffVisibility: Math.max(0, -visibility) });
            ctx.save();
            ctx.globalAlpha = 0.5 - 0.5 * Math.cos(Math.PI * phase);
            ctx.drawImage(transition, 0, 0);
            ctx.restore();
          } else {
            renderStageCanvasFrame(ctx, scene, mixTime, cfg.width, cfg.height, options);
          }
        };

        const keyTargets = [];
        if (shardId === 0 && cfg.captureKeyframes) {
          if (loop) {
            const word = scene.lyricWords.find(w => w.startTime > loop.start + loopDuration * 0.12 &&
              w.startTime < loop.end - 0.5 && w.endTime - w.startTime >= 0.24 &&
              !scene.chords.some(c => c.startTime > w.startTime && c.startTime < w.startTime + 0.55));
            const offset = Math.min(1.45, word ? word.startTime - loop.start + 0.13 : loopDuration * 0.24);
            const prefix = cfg.combined ? cfg.prefix + '_act1_' : 'decon_';
            stages.forEach((stage, i) => {
              const lane = stage.options.activeLanes.at(-1);
              const stemSuffix = stage.options.activeAudioStems?.at(-1);
              const suffix = i === stages.length - 1 ? 'full'
                : stemSuffix ? stemSuffix : lane === 'harmony' ? scene.harmonyLabel.toLowerCase() : lane;
              keyTargets.push({ name: prefix + '0' + (i + 1) + '_' + suffix, elapsed: i * loopDuration + offset });
            });
            if (cfg.combined) {
              // Also show the unobstructed score after the layer caption dissolves.
              keyTargets.push({ name: prefix + 'settled', elapsed: hookDuration - 0.44 * loopDuration });
              keyTargets.push({ name: cfg.prefix + '_handoff', elapsed: hookDuration + loop.handoffSamples / (2 * loop.sampleRate) });
            }
          }
          if (includeMix) {
            const drop = dropTime - start;
            const word = scene.lyricWords.find(w => w.startTime > dropTime + 0.4 && w.startTime < dropTime + 4
              && w.endTime - w.startTime >= 0.5);
            if (cfg.combined) {
              const prefix = cfg.prefix + '_act2_';
              keyTargets.push(
                { name: prefix + '01_buildup', elapsed: hookDuration + Math.max(0.4, drop - 1.1) },
                { name: prefix + '02_drop', elapsed: hookDuration + drop + 0.3 },
                { name: prefix + '03_chorus', elapsed: hookDuration + (word ? word.startTime - start + 0.25 : drop + 3.6) },
              );
            } else {
              const prefix = cfg.mode === 'rhythmgame' ? 'pro' : cfg.mode;
              const calmCue = scene.arrangementCues.find(c => c.label === 'Bass Out' &&
                c.time + 1.5 >= start && c.time < dropTime - 4);
              keyTargets.push(
                { name: prefix + '_01_calm', elapsed: calmCue ? calmCue.time + 1.35 - start : Math.max(0.8, Math.min(drop - 7.5, duration * 0.14)) },
                { name: prefix + '_02_buildup', elapsed: Math.max(1.0, drop - 0.85) },
                { name: prefix + '_03_drop', elapsed: Math.min(duration - 0.2, drop + 0.28) },
                { name: prefix + '_04_chorus', elapsed: Math.min(duration - 0.4, drop + 3.6) },
              );
            }
          }
        }
        if (shardId === 0 && cfg.captureStyleShowcase) {
          const elapsed = includeMix ? hookDuration + Math.min(duration - 0.4, dropTime - start + 3.6)
            : hookDuration - loopDuration * 0.65;
          for (const st of ['anthem', 'cyber', 'golden', 'aurora']) {
            keyTargets.push({ name: `style_${st}_${cfg.mode}`, elapsed, style: st });
          }
        }

        for (const kt of keyTargets) {
          const frame = Math.max(0, Math.min(totalFrames - 1, Math.round(kt.elapsed * cfg.fps)));
          drawFrame(frame, kt.style);
          const pngBlob = await new Promise((res) => canvas.toBlob(res, 'image/png'));
          await post('/keyframe?name=' + encodeURIComponent(kt.name) + '&frame=' + frame, pngBlob);
        }

        if (cfg.keyframesOnly) {
          await post('/done?shard=' + shardId);
          return;
        }

        // Prefer zero-copy in-browser WebCodecs H.264 Annex-B encoding when requested/auto,
        // running parallel OffscreenCanvas Web Workers inside one browser process.
        let useWebCodecs = plan.transport === 'webcodecs' && typeof VideoEncoder !== 'undefined';
        let webEncCfg = null;
        if (useWebCodecs) {
          const codec = cfg.width * cfg.height * cfg.fps > 1280 * 720 * 30 ? 'avc1.640032' : 'avc1.42e01f';
          webEncCfg = {
            codec,
            width: cfg.width,
            height: cfg.height,
            bitrate: plan.bitrate || 2_400_000,
            framerate: cfg.fps,
            avc: { format: 'annexb' },
            hardwareAcceleration: 'no-preference',
            latencyMode: 'realtime',
          };
          const sup = await VideoEncoder.isConfigSupported(webEncCfg);
          if (!sup.supported) {
            webEncCfg.codec = 'avc1.4d002a';
            const sup2 = await VideoEncoder.isConfigSupported(webEncCfg);
            useWebCodecs = !!sup2.supported;
          }
        }

        if (useWebCodecs && webEncCfg) {
          const allRanges = Array.isArray(plan.ranges) && plan.ranges.length > 0
            ? plan.ranges
            : [[frameStart, frameEnd]];
          if (shardId === 0 && allRanges.length > 1 && typeof Worker !== 'undefined' && typeof OffscreenCanvas !== 'undefined') {
            const workerCfg = {
              width: cfg.width, height: cfg.height, fps: cfg.fps,
              mode: cfg.mode, style: cfg.style, combined: cfg.combined,
            };
            const roomAssets = prepareRoomAssets ? prepareRoomAssets(scene, artwork ?? undefined, cfg.height) : null;
            await Promise.all(allRanges.map(async (range, idx) => {
              const transfers = [];
              let bm = null;
              let prebakedRoom = null;
              if (roomAssets) {
                const washBm = await createImageBitmap(roomAssets.wash);
                const vigBm = await createImageBitmap(roomAssets.vignette);
                const sheenBm = roomAssets.sheen ? await createImageBitmap(roomAssets.sheen) : null;
                const recBm = roomAssets.record ? await createImageBitmap(roomAssets.record) : null;
                transfers.push(washBm, vigBm);
                if (sheenBm) transfers.push(sheenBm);
                if (recBm) transfers.push(recBm);
                prebakedRoom = {
                  wash: washBm, vignette: vigBm, sheen: sheenBm, record: recBm,
                  exposure: roomAssets.exposure,
                };
              } else if (artwork) {
                bm = await createImageBitmap(artwork);
                transfers.push(bm);
              }
              return new Promise((resolve, reject) => {
                const w = idx < prewarmPool.length ? prewarmPool[idx] : new Worker('/worker.js');
                w.onmessage = (ev) => {
                  w.terminate();
                  if (ev.data && ev.data.error) reject(new Error(ev.data.error));
                  else resolve();
                };
                w.onerror = (err) => {
                  w.terminate();
                  reject(new Error(err.message || 'Stage worker failed'));
                };
                w.postMessage({
                  shardId: idx,
                  frameStart: range[0],
                  frameEnd: range[1],
                  cfg: workerCfg,
                  scene,
                  loop,
                  start,
                  highlight,
                  masks,
                  webEncCfg,
                  artwork: bm,
                  prebakedRoom,
                }, transfers);
              });
            }));
            for (let k = allRanges.length; k < prewarmPool.length; k += 1) {
              prewarmPool[k].terminate();
            }
            return;
          }
          const encodedChunks = [];
          let encodedBytes = 0;
          let encError = null;
          let framesEncoded = 0;
          let dequeueResolve = null;
          const enc = new VideoEncoder({
            output: (chunk) => {
              const buf = new Uint8Array(chunk.byteLength);
              chunk.copyTo(buf);
              encodedChunks.push(buf);
              encodedBytes += buf.byteLength;
              framesEncoded += 1;
            },
            error: (err) => {
              encError = err;
              if (dequeueResolve) { const r = dequeueResolve; dequeueResolve = null; r(); }
            },
          });
          enc.ondequeue = () => {
            if (dequeueResolve && enc.encodeQueueSize < 12) {
              const r = dequeueResolve;
              dequeueResolve = null;
              r();
            }
          };
          enc.configure(webEncCfg);
          const frameUs = 1_000_000 / cfg.fps;
          const gop = Math.max(cfg.fps * 2, cfg.fps * 4);
          let flushInflight = Promise.resolve();

          const shipEncoded = async () => {
            if (encodedChunks.length === 0) return;
            const merged = new Uint8Array(encodedBytes);
            let off = 0;
            for (const part of encodedChunks) {
              merged.set(part, off);
              off += part.byteLength;
            }
            const count = framesEncoded;
            encodedChunks.length = 0;
            encodedBytes = 0;
            framesEncoded = 0;
            const prev = flushInflight;
            await prev;
            flushInflight = post('/h264?shard=' + shardId + '&frames=' + count, merged);
          };

          for (let frame = frameStart; frame < frameEnd; frame += 1) {
            if (encError) throw encError;
            drawFrame(frame);
            const localIdx = frame - frameStart;
            const vf = new VideoFrame(canvas, {
              timestamp: Math.round(localIdx * frameUs),
              duration: Math.round(frameUs),
            });
            enc.encode(vf, { keyFrame: localIdx === 0 || (localIdx % gop === 0) });
            vf.close();
            while (enc.encodeQueueSize >= 12) {
              await new Promise((r) => { dequeueResolve = r; });
              if (encError) throw encError;
            }
            if (encodedBytes >= 4 * 1024 * 1024) {
              await shipEncoded();
            }
          }
          await enc.flush();
          if (encError) throw encError;
          enc.close();
          await shipEncoded();
          await flushInflight;
          await post('/done?shard=' + shardId);
          return;
        }

        // Fallback: stream raw RGBA frames directly with double-buffered HTTP POSTs.
        const frameBytes = cfg.width * cfg.height * 4;
        const batchFrames = frameBytes > 4500000 ? 2 : 4;
        let activeBuf = new Uint8Array(frameBytes * batchFrames);
        let spareBuf = new Uint8Array(frameBytes * batchFrames);
        let filled = 0;
        let inflight = Promise.resolve();

        const flushRaw = async () => {
          if (filled === 0) return;
          const sendBuf = activeBuf.subarray(0, filled * frameBytes);
          const prev = inflight;
          const nextSpare = activeBuf;
          activeBuf = spareBuf;
          spareBuf = nextSpare;
          filled = 0;
          await prev;
          inflight = post('/frames?shard=' + shardId, sendBuf);
        };

        for (let frame = frameStart; frame < frameEnd; frame += 1) {
          drawFrame(frame);
          const img = ctx.getImageData(0, 0, cfg.width, cfg.height).data;
          activeBuf.set(img, filled * frameBytes);
          filled += 1;
          if (filled >= batchFrames) {
            await flushRaw();
          }
        }
        await flushRaw();
        await inflight;
        await post('/done?shard=' + shardId);
      } catch (err) {
        await fetch('/error', { method: 'POST', body: String(err && err.stack ? err.stack : err) });
      }
    })();
  </script>
</body>
</html>
"""


class StagePrewarmSession:
    """Pre-launched headless browser + HTTP server overlapped with AI analysis to hide ~1.2s startup."""

    def __init__(
        self,
        *,
        width: int,
        height: int,
        bundle_js: str,
        artwork_data: bytes | None,
        prewarm_workers: int = 0,
        audio_m4a: Path | None = None,
        audio_proc: subprocess.Popen | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.bundle_js = bundle_js
        self.artwork_data = artwork_data
        self.prewarm_workers = prewarm_workers
        self.audio_m4a = audio_m4a
        self.audio_proc = audio_proc
        self.profile_dir = Path(tempfile.mkdtemp(prefix="musicscope-stage-"))
        self.ready = threading.Event()
        self.config_payload: bytes = b"{}"
        self.post_handler: list = [None]
        self.plan_handler: list = [None]
        self.closed = False

        sess = self

        class PrewarmHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                return

            def do_GET(self) -> None:
                from urllib.parse import parse_qs, urlsplit
                parsed = urlsplit(self.path)
                route = parsed.path
                if route == "/":
                    body = DRIVER_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif route == "/bundle.js":
                    body = sess.bundle_js.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/javascript; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif route == "/worker.js":
                    body = WORKER_JS.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/javascript; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif route == "/bg-image" and sess.artwork_data is not None:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(sess.artwork_data)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    self.wfile.write(sess.artwork_data)
                elif route == "/config.json":
                    if not sess.ready.wait(timeout=180.0) or sess.closed:
                        self.send_response(503)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(sess.config_payload)))
                    self.end_headers()
                    self.wfile.write(sess.config_payload)
                elif route == "/plan.json" and sess.plan_handler[0] is not None:
                    sess.plan_handler[0](self, parse_qs(parsed.query))
                else:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

            def do_POST(self) -> None:
                if not sess.ready.wait(timeout=180.0) or sess.post_handler[0] is None:
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                sess.post_handler[0](self)

        class _PrewarmHTTPServer(http.server.ThreadingHTTPServer):
            request_queue_size = 128
            daemon_threads = True
            allow_reuse_address = True

        self.server = _PrewarmHTTPServer(("127.0.0.1", 0), PrewarmHandler)
        self.port = self.server.server_port
        self.server_thread = threading.Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.02),
            daemon=True,
        )
        self.server_thread.start()
        browser_exe = find_browser_executable()
        shard_profile = self.profile_dir / "p_0"
        shard_profile.mkdir(parents=True, exist_ok=True)
        q_str = f"shard=0&prewarm={max(0, int(prewarm_workers))}&art={1 if artwork_data else 0}"
        self.browser_proc = subprocess.Popen(
            [
                browser_exe,
                "--headless=new",
                *(["--edge-skip-compat-layer-relaunch"] if Path(browser_exe).name.lower() == "msedge.exe" else []),
                "--disable-gpu",
                "--disable-gpu-vsync",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
                "--disable-backgrounding-occluded-windows",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-mode",
                "--mute-audio",
                f"--user-data-dir={shard_profile}",
                f"--window-size={width},{height}",
                f"http://127.0.0.1:{self.port}/?{q_str}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.ready.set()
        try:
            self.server.shutdown()
            self.server.server_close()
        except Exception:
            pass
        if self.browser_proc.poll() is None:
            self.browser_proc.kill()
            try:
                self.browser_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if self.audio_proc is not None and self.audio_proc.poll() is None:
            self.audio_proc.kill()
            try:
                self.audio_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        for _ in range(10):
            try:
                shutil.rmtree(self.profile_dir)
                break
            except FileNotFoundError:
                break
            except OSError:
                time.sleep(0.1)


def start_stage_prewarm(
    *,
    width: int,
    height: int,
    bundle_js: str,
    artwork_data: bytes | None,
    prewarm_workers: int = 0,
    master_audio: Path | None = None,
    master_gain: float = 1.0,
    duration: float = 0.0,
    quality: str = "balanced",
) -> StagePrewarmSession | None:
    """Launch headless Edge, pre-spawn workers, and optional AAC pre-encoder early while Stage 2 runs on GPU."""
    try:
        sess = StagePrewarmSession(
            width=width,
            height=height,
            bundle_js=bundle_js,
            artwork_data=artwork_data,
            prewarm_workers=prewarm_workers,
        )
        if master_audio is not None and master_audio.is_file() and duration > 0.5:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            _, _, audio_bitrate = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["balanced"])
            fade_out_start = max(0.0, duration - 0.55)
            af_chain = f"volume={master_gain:.6f},afade=t=in:st=0:d=0.30,afade=t=out:st={fade_out_start:.3f}:d=0.55"
            audio_m4a = sess.profile_dir / "audio.m4a"
            sess.audio_m4a = audio_m4a
            sess.audio_proc = subprocess.Popen(
                [
                    ffmpeg_exe, "-y", "-loglevel", "error",
                    "-ss", "0.000000", "-t", f"{duration:.6f}", "-threads", "2",
                    "-i", str(master_audio), "-af", af_chain,
                    "-vn", "-c:a", "aac", "-b:a", audio_bitrate, str(audio_m4a),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        return sess
    except Exception:
        return None


def render_stage_video(
    job_dir: Path,
    output_mp4: Path | None,
    mode: str = "rhythmgame",
    style: str = "auto",
    start: float = 0.0,
    duration: float = 20.0,
    auto_highlight: float = 0.0,
    width: int = 1920,
    height: int = 1080,
    fps: int = 60,
    keyframes_dir: Path | None = None,
    capture_style_showcase: bool = False,
    key: str | None = None,
    deconstruct: bool = False,
    deconstruct_bars: int = 0,
    combined: bool = False,
    lyrics_path: Path | None = None,
    bg_image: Path | None = None,
    bg_vinyl: str = "auto",
    keyframes_only: bool = False,
    instruments_mode: str = "auto",
    quality: str = "high",
    workers: int = 0,
    encoder: str = "auto",
    renderer: str = "auto",
    precomputed: dict | None = None,
    prewarm: StagePrewarmSession | None = None,
    gpu_prewarm: object = None,
) -> dict:
    from urllib.parse import parse_qs, urlsplit

    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {VALID_MODES}.")
    if style not in VALID_STYLES:
        raise ValueError(f"Unsupported style '{style}'. Choose from {VALID_STYLES}.")
    if bg_vinyl not in VALID_VINYL_MODES:
        raise ValueError(f"Unsupported vinyl mode '{bg_vinyl}'. Choose from {VALID_VINYL_MODES}.")
    if instruments_mode not in VALID_INSTRUMENT_MODES:
        raise ValueError(f"Unsupported instruments mode '{instruments_mode}'. Choose from {VALID_INSTRUMENT_MODES}.")
    if quality not in QUALITY_PRESETS:
        raise ValueError(f"Unsupported quality preset '{quality}'. Choose from {VALID_QUALITIES}.")
    env_enc = os.environ.get("MUSICSCOPE_ENCODER", "").strip().lower()
    if env_enc in VALID_ENCODERS and encoder == "auto":
        encoder = env_enc
    if encoder not in VALID_ENCODERS:
        raise ValueError(f"Unsupported encoder '{encoder}'. Choose from {VALID_ENCODERS}.")
    env_rend = os.environ.get("MUSICSCOPE_RENDERER", "").strip().lower()
    if env_rend in VALID_RENDERERS and renderer == "auto":
        renderer = env_rend
    if renderer not in VALID_RENDERERS:
        raise ValueError(f"Unsupported renderer '{renderer}'. Choose from {VALID_RENDERERS}.")
    requested_workers = workers
    use_webcodecs = encoder in ("auto", "webcodecs")
    if workers <= 0:
        env_workers = os.environ.get("MUSICSCOPE_RENDER_WORKERS", "").strip()
        if env_workers.isdigit() and int(env_workers) > 0:
            workers = int(env_workers)
        elif use_webcodecs:
            workers = min(10, max(2, ((os.cpu_count() or 4) * 5) // 8))
        else:
            workers = min(8, max(2, (os.cpu_count() or 4) // 2))
    scale_factor = (width * height * fps) / (1280 * 720 * 30)
    webcodecs_bitrate = int(round(WEBCODECS_BASE_BITRATE[quality] * max(0.5, scale_factor ** 0.78)))
    _, _, audio_bitrate = QUALITY_PRESETS[quality]
    if keyframes_only and keyframes_dir is None:
        raise ValueError("--keyframes-only requires --keyframes-dir.")
    if not keyframes_only and output_mp4 is None:
        raise ValueError("--output is required when rendering video.")
    if (combined or deconstruct) and mode != "rhythmgame":
        raise ValueError("Deconstruction uses the four instrument lanes of --mode rhythmgame.")
    if deconstruct_bars < 0:
        raise ValueError("--deconstruct-bars must be zero (automatic) or positive.")
    if fps < 1 or min(width, height) < 2 or width % 2 or height % 2:
        raise ValueError("Use positive fps and even video dimensions.")

    result_path = job_dir / "result.json"
    pre = precomputed or {}
    if "result_data" not in pre and not result_path.is_file():
        raise FileNotFoundError(f"Missing result.json in {job_dir}")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    result_data = pre["result_data"] if "result_data" in pre else json.loads(result_path.read_text(encoding="utf-8"))
    needs_pitch = mode in ("pianoroll", "rhythmgame", "melody")
    if "multi_inst" in pre:
        multi_inst = pre["multi_inst"]
    else:
        multi_inst = (
            ensure_multi_instrument_analysis(job_dir, allow_compute=(instruments_mode == "on"))
            if needs_pitch and instruments_mode != "off"
            else None
        )
    has_multi_notes = bool(multi_inst and multi_inst.get("notes"))

    # Run independent CPU setup tasks concurrently, reusing any precomputed artifacts from make_mv.
    with ThreadPoolExecutor(max_workers=4) as setup_pool:
        fut_art = None if ("artwork" in pre and bg_image is None) else setup_pool.submit(load_stage_artwork, job_dir, bg_image, ffmpeg_exe)
        fut_bundle = None if "bundle_js" in pre else setup_pool.submit(bundle_stage_renderer)
        fut_stems = None if "stems" in pre else setup_pool.submit(analyze_stems, job_dir)
        fut_nvenc = setup_pool.submit(_detect_nvenc, ffmpeg_exe) if (not keyframes_only and not use_webcodecs and encoder == "auto") else None
        envelopes, master_audio, stats = pre["stems"] if fut_stems is None else fut_stems.result()
        artwork_data, artwork_source = pre["artwork"] if fut_art is None else fut_art.result()
        bundle_js = pre["bundle_js"] if fut_bundle is None else fut_bundle.result()
        if fut_nvenc is not None:
            fut_nvenc.result()

    active = [name for name in LANE_STEMS.values() if stats[name]["active"]]
    with ThreadPoolExecutor(max_workers=3) as feat_pool:
        fut_theory = (
            None
            if ("theory" in pre and key is None)
            else (
                feat_pool.submit(compute_chords_and_key, job_dir, result_data, key, active_stems=active)
                if mode == "rhythmgame" else None
            )
        )
        fut_melody = (
            None
            if ("melodies" in pre and (has_multi_notes or "harmony_bars" in pre))
            else (
                feat_pool.submit(compute_melody_contours, job_dir, stem_stats=stats, skip_harmony_cqt=has_multi_notes)
                if needs_pitch else None
            )
        )
        fut_lyrics = (
            None
            if ("lyrics" in pre and lyrics_path is None)
            else (
                feat_pool.submit(
                    compute_lyric_words,
                    job_dir,
                    envelopes.get("vocals", []),
                    stem_stats=stats,
                    lyrics_path=lyrics_path,
                    filename=result_data.get("filename", ""),
                )
                if mode == "rhythmgame" else None
            )
        )
        theory = pre["theory"] if (fut_theory is None and "theory" in pre and mode == "rhythmgame") else (fut_theory.result() if fut_theory is not None else None)
        melodies, harmony_bars = (pre["melodies"], list(pre.get("harmony_bars") or [])) if (fut_melody is None and "melodies" in pre and needs_pitch) else (fut_melody.result() if fut_melody is not None else ([], []))
        lyrics = pre["lyrics"] if (fut_lyrics is None and "lyrics" in pre and mode == "rhythmgame") else (fut_lyrics.result() if fut_lyrics is not None else {"words": []})

    # Suppress borderline instrumental bleed (e.g. flute/whistle in htdemucs_6s vocals) when Whisper finds no speech.
    voc_stat = stats.get("vocals")
    if (
        isinstance(voc_stat, dict)
        and voc_stat.get("active")
        and float(voc_stat.get("relRms", 0.0)) < 0.18
        and lyrics.get("source") == "whisper"
        and len(lyrics.get("words") or []) < 3
        and float(lyrics.get("reliability", 0.0)) < 0.25
    ):
        voc_stat["active"] = False
        melodies = [m for m in melodies if m.get("instrument") != "vocals"]

    multi_instruments_meta: list[dict] = list(pre.get("multi_instruments_meta") or [])
    if has_multi_notes and multi_inst is not None:
        multi_instruments_meta = list(multi_inst.get("instruments", []))
        harmony_bars = [
            {
                "instrument": "other",
                "instrumentTag": note["instrument"],
                "audioStem": note.get("audioStem", "other"),
                "startTime": note["startTime"],
                "endTime": note["endTime"],
                "midi": note["midi"],
                "energy": note["energy"],
            }
            for note in multi_inst["notes"]
        ]

    # Native Numba Direct-NV12 + PyAV h264_nvenc path (~3.3s full song vs ~9.7s browser)
    gpu_eligible = (
        mode == "rhythmgame"
        and not combined
        and not deconstruct
        and not keyframes_only
        and keyframes_dir is None
        and not capture_style_showcase
        and output_mp4 is not None
        and encoder in ("auto", "nvenc")
    )
    use_gpu_renderer = False
    gpu_mod = None
    if renderer in ("auto", "gpu") and gpu_eligible:
        try:
            if __package__:
                from . import stage_node_bridge as _snb
            else:
                import stage_node_bridge as _snb
            if gpu_prewarm is not None or _snb.has_nvenc_pyav():
                if __package__:
                    from . import stage_gpu_renderer as gpu_mod  # type: ignore[no-redef]
                else:
                    import stage_gpu_renderer as gpu_mod  # type: ignore[no-redef]
                use_gpu_renderer = True
            elif renderer == "gpu":
                raise RuntimeError("Native GPU renderer requested, but PyAV h264_nvenc is unavailable.")
        except Exception:
            if renderer == "gpu":
                raise
            use_gpu_renderer = False

    if use_gpu_renderer and gpu_mod is not None and output_mp4 is not None:
        if prewarm is not None:
            prewarm.close()
        import io as _io
        from PIL import Image as _PILImage

        art_pixels = None
        art_w = 0
        art_h = 0
        art_src = artwork_source
        if artwork_data and art_src != "none":
            try:
                _im = _PILImage.open(_io.BytesIO(artwork_data)).convert("RGBA")
                art_w, art_h = _im.size
                art_pixels = np.asarray(_im.resize((48, 48), _PILImage.Resampling.BILINEAR), dtype=np.uint8).ravel().tolist()
            except Exception:
                art_src = "none"
                art_pixels = None

        t_gpu0 = time.perf_counter()
        sess = gpu_prewarm
        if sess is None:
            sess = gpu_mod.start_gpu_prewarm(
                bundle_js=bundle_js,
                master_audio=None,
                ffmpeg_exe=ffmpeg_exe,
            )
            if sess is None:
                raise RuntimeError("Failed to start Node.js StageScene builder for native GPU renderer.")
        try:
            scene = sess.build_scene({
                "result": result_data,
                "envelopes": envelopes,
                "envelopeHz": 100,
                "style": style,
                "melodies": melodies,
                "harmonyBars": harmony_bars,
                "lyrics": lyrics["words"],
                "theory": theory,
                "stemStats": stats,
                "multiInstruments": multi_instruments_meta,
                "artPixels": art_pixels,
                "artWidth": art_w,
                "artHeight": art_h,
                "artworkSource": art_src,
                "bgVinyl": bg_vinyl,
                "autoHighlight": auto_highlight,
                "start": start,
                "duration": duration,
            })
            clip_s = float(scene["clipStart"])
            clip_d = float(scene["clipDuration"])
            full_dur = float(result_data.get("duration", 0.0))
            is_full_clip = clip_s <= 0.01 and clip_d >= full_dur - 0.15
            if "master_gain" in pre and is_full_clip:
                gain = float(pre["master_gain"])
            else:
                gain = _highlight_gain(master_audio, clip_s, clip_d)
            use_pre_aac = bool(is_full_clip and sess.audio_m4a is not None and (sess.audio_proc is not None or sess.audio_m4a.is_file()))
            n_gpu_workers = requested_workers if requested_workers > 0 else min(16, max(4, os.cpu_count() or 8))
            summary = gpu_mod.render_stage_video_gpu_nvenc(
                scene=scene,
                output_mp4=output_mp4,
                width=width,
                height=height,
                fps=fps,
                artwork_data=artwork_data if art_src != "none" else None,
                master_audio=master_audio,
                master_gain=gain,
                quality=quality,
                ffmpeg_exe=ffmpeg_exe,
                audio_bitrate=audio_bitrate,
                preencoded_audio_m4a=sess.audio_m4a if use_pre_aac else None,
                preencoded_audio_proc=sess.audio_proc if use_pre_aac else None,
                num_workers=n_gpu_workers,
            )
            summary["artwork"] = {"source": art_src, "width": art_w, "height": art_h, "vinylMode": bg_vinyl}
            summary["lyrics"] = {k: v for k, v in lyrics.items() if k not in ("words", "stamp")}
            summary["elapsed_seconds"] = round(time.perf_counter() - t_gpu0, 2)
            return summary
        finally:
            sess.close()

    if gpu_prewarm is not None:
        try:
            gpu_prewarm.close()  # type: ignore[attr-defined]
        except Exception:
            pass

    browser_exe = find_browser_executable()

    if not keyframes_only and output_mp4 is not None:
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
    if keyframes_dir is not None:
        keyframes_dir.mkdir(parents=True, exist_ok=True)

    prefix = output_mp4.stem if output_mp4 is not None else keyframes_dir.name if keyframes_dir else "stage"
    config_payload = json.dumps({
        "result": result_data,
        "envelopes": envelopes,
        "melodies": melodies,
        "harmonyBars": harmony_bars,
        "multiInstruments": multi_instruments_meta,
        "theory": theory,
        "stemStats": stats,
        "layered": combined or deconstruct,
        "combined": combined,
        "deconstructBars": deconstruct_bars,
        "lyrics": lyrics["words"],
        "prefix": prefix.removeprefix("demo_").removesuffix("_1080p60").removesuffix("_combined"),
        "envelopeHz": 100,
        "mode": mode,
        "style": style,
        "artworkSource": artwork_source,
        "bgVinyl": bg_vinyl,
        "start": start,
        "duration": duration,
        "autoHighlight": auto_highlight,
        "width": width,
        "height": height,
        "fps": fps,
        "captureKeyframes": keyframes_dir is not None,
        "keyframesOnly": keyframes_only,
        "captureStyleShowcase": capture_style_showcase and keyframes_dir is not None,
    }, separators=(",", ":")).encode("utf-8")

    frame_bytes = width * height * 4
    state_lock = threading.Lock()
    state: dict = {
        "shards": {},
        "shard_files": [],
        "num_shards": 1,
        "finished_shards": 0,
        "ranges": [],
        "audio_args": [],
        "audio_proc": None,
        "audio_m4a": None,
        "encoder_used": None,
        "meta": None,
        "loop": None,
        "frames_written": 0,
        "keyframes": {},
        "spawn_shards": threading.Event(),
        "done": threading.Event(),
        "error": None,
    }

    def _start_ffmpeg_pipe(dest: Path, *, audio_args: list[str], sharded: bool, x264_threads: int) -> tuple[subprocess.Popen, str]:
        v_args, used = _video_encoder_args(ffmpeg_exe, quality, encoder, sharded=sharded, x264_threads=x264_threads)
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "rgba",
            "-s", f"{width}x{height}",
            "-framerate", str(fps),
            "-i", "-",
            *audio_args,
            *v_args,
            *(["-c:a", "aac", "-b:a", audio_bitrate, "-movflags", "+faststart"] if audio_args else ["-an"]),
            str(dest),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return proc, used

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            route = parsed.path
            if route == "/":
                body = DRIVER_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif route == "/bundle.js":
                body = bundle_js.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif route == "/worker.js":
                body = WORKER_JS.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif route == "/config.json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(config_payload)))
                self.end_headers()
                self.wfile.write(config_payload)
            elif route == "/plan.json":
                query = parse_qs(parsed.query)
                shard_id = int(query.get("shard", ["0"])[0])
                ranges = state["ranges"]
                if shard_id < 0 or shard_id >= len(ranges):
                    self.send_response(404)
                    self.end_headers()
                    return
                f_start, f_end = ranges[shard_id]
                body = json.dumps({
                    "totalFrames": state["meta"]["totalFrames"],
                    "loop": state["loop"],
                    "frameStart": f_start,
                    "frameEnd": f_end,
                    "shard": shard_id,
                    "transport": "webcodecs" if use_webcodecs else "raw",
                    "bitrate": webcodecs_bitrate,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif route == "/bg-image" and artwork_data is not None:
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(artwork_data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(artwork_data)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            try:
                self.handle_post()
            except Exception as exc:
                state["error"] = str(exc)
                state["done"].set()
                self.send_error(500, "Unable to process stage data")

        def handle_post(self) -> None:
            parsed = urlsplit(self.path)
            route = parsed.path
            query = parse_qs(parsed.query)
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""

            if route == "/start":
                meta = json.loads(body.decode("utf-8"))
                state["meta"] = meta
                clip_start = float(meta["start"])
                clip_dur = float(meta["duration"])
                loop = None
                if meta["selection"] is not None:
                    selection = meta["selection"]
                    audio = profile_dir / "layers.wav"
                    loop = build_deconstruction_audio(
                        job_dir, selection["start"], selection["end"], None if keyframes_only else audio,
                        active_lanes=meta["loopLanes"],
                        highlight=(clip_start, clip_start + clip_dur) if combined else None,
                        audio_stage_stems=meta.get("audioStageStems"),
                    )
                    if loop["stageCount"] != len(meta["banners"]):
                        raise RuntimeError("Audio layers and stage masks disagree.")
                    clip_dur = loop["totalSamples"] / loop["sampleRate"]
                    audio_args = ["-threads", "2", "-i", str(audio)]
                    meta.update(duration=clip_dur, loop=loop)
                else:
                    audio_args = []
                    if not keyframes_only:
                        fade_out_start = max(0.0, clip_dur - 0.55)
                        if "master_gain" in pre and clip_start <= 0.01 and clip_dur >= float(result_data.get("duration", 0.0)) - 0.1:
                            gain = float(pre["master_gain"])
                        else:
                            gain = _highlight_gain(master_audio, clip_start, clip_dur)
                        af_chain = f"volume={gain:.6f},afade=t=in:st=0:d=0.30,afade=t=out:st={fade_out_start:.3f}:d=0.55"
                        audio_args = ["-ss", f"{clip_start:.6f}", "-t", f"{clip_dur:.6f}", "-threads", "2",
                                      "-i", str(master_audio), "-af", af_chain]
                total_frames = max(1, round(clip_dur * fps))
                meta["totalFrames"] = total_frames
                state["loop"] = loop
                state["audio_args"] = audio_args

                num_shards = 1 if (keyframes_only or workers <= 1 or total_frames < 180) else min(
                    workers, max(1, total_frames // 120)
                )
                ranges: list[tuple[int, int]] = []
                for idx in range(num_shards):
                    a = (idx * total_frames) // num_shards
                    b = ((idx + 1) * total_frames) // num_shards
                    ranges.append((a, b))
                state["num_shards"] = num_shards
                state["ranges"] = ranges

                if not keyframes_only:
                    if use_webcodecs:
                        for idx in range(num_shards):
                            shard_file = profile_dir / f"shard_{idx:02d}.h264"
                            fh = shard_file.open("wb")
                            state["shards"][idx] = {"h264_fh": fh, "ffmpeg": None, "lock": threading.Lock()}
                            state["shard_files"].append(shard_file)
                        state["encoder_used"] = "webcodecs_h264"
                        # Reuse pre-started AAC encoder when full-song prewarm is active, else launch now.
                        if (
                            prewarm is not None
                            and prewarm.audio_proc is not None
                            and prewarm.audio_m4a is not None
                            and meta["selection"] is None
                            and clip_start <= 0.01
                            and clip_dur >= float(result_data.get("duration", 0.0)) - 0.15
                        ):
                            state["audio_m4a"] = prewarm.audio_m4a
                            state["audio_proc"] = prewarm.audio_proc
                        elif audio_args:
                            audio_m4a = profile_dir / "audio.m4a"
                            audio_cmd = [
                                ffmpeg_exe,
                                "-y",
                                "-loglevel", "error",
                                *audio_args,
                                "-vn",
                                "-c:a", "aac",
                                "-b:a", audio_bitrate,
                                str(audio_m4a),
                            ]
                            state["audio_m4a"] = audio_m4a
                            state["audio_proc"] = subprocess.Popen(
                                audio_cmd,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE,
                            )
                    elif num_shards == 1:
                        proc, used = _start_ffmpeg_pipe(
                            output_mp4,
                            audio_args=audio_args,
                            sharded=False,
                            x264_threads=min(4, max(2, os.cpu_count() or 2)),
                        )
                        state["shards"][0] = {"h264_fh": None, "ffmpeg": proc, "lock": threading.Lock()}
                        state["encoder_used"] = used
                    else:
                        per_threads = max(1, (os.cpu_count() or 4) // num_shards)
                        for idx in range(num_shards):
                            shard_file = profile_dir / f"shard_{idx:02d}.mp4"
                            proc, used = _start_ffmpeg_pipe(
                                shard_file,
                                audio_args=[],
                                sharded=True,
                                x264_threads=per_threads,
                            )
                            state["shards"][idx] = {"h264_fh": None, "ffmpeg": proc, "lock": threading.Lock()}
                            state["shard_files"].append(shard_file)
                            state["encoder_used"] = used
                        state["spawn_shards"].set()

                response = json.dumps({
                    "totalFrames": total_frames,
                    "loop": loop,
                    "frameStart": ranges[0][0],
                    "frameEnd": ranges[0][1],
                    "ranges": ranges,
                    "shard": 0,
                    "transport": "webcodecs" if use_webcodecs else "raw",
                    "bitrate": webcodecs_bitrate,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)
                return

            if route == "/keyframe" and keyframes_dir is not None:
                name = query.get("name", ["frame"])[0]
                safe_name = "".join(c for c in name if c.isalnum() or c in ("_", "-"))
                (keyframes_dir / f"{safe_name}.png").write_bytes(body)
                state["keyframes"][safe_name + ".png"] = int(query["frame"][0])
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            if route == "/h264":
                shard_id = int(query.get("shard", ["0"])[0])
                n_frames = int(query.get("frames", ["0"])[0])
                shard = state["shards"].get(shard_id)
                if shard is None or shard["h264_fh"] is None:
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if body:
                    with shard["lock"]:
                        shard["h264_fh"].write(body)
                with state_lock:
                    state["frames_written"] += n_frames
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            if route == "/frames":
                shard_id = int(query.get("shard", ["0"])[0])
                shard = state["shards"].get(shard_id)
                if shard is None or shard["ffmpeg"] is None or shard["ffmpeg"].stdin is None:
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if not body or len(body) % frame_bytes != 0:
                    raise ValueError(f"Invalid RGBA frame batch size ({len(body)} vs {frame_bytes}).")
                n_frames = len(body) // frame_bytes
                with shard["lock"]:
                    shard["ffmpeg"].stdin.write(body)
                with state_lock:
                    state["frames_written"] += n_frames
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            if route == "/done":
                shard_id = int(query.get("shard", ["0"])[0])
                shard = state["shards"].get(shard_id)
                if shard is not None:
                    with shard["lock"]:
                        if shard["h264_fh"] is not None:
                            try:
                                shard["h264_fh"].close()
                            except OSError:
                                pass
                        if shard["ffmpeg"] is not None and shard["ffmpeg"].stdin is not None:
                            try:
                                shard["ffmpeg"].stdin.close()
                            except OSError:
                                pass
                with state_lock:
                    state["finished_shards"] += 1
                    all_done = state["finished_shards"] >= state["num_shards"]
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                if all_done:
                    state["done"].set()
                return

            if route == "/error":
                state["error"] = body.decode("utf-8", errors="replace")
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                state["done"].set()
                return

            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    class _StageHTTPServer(http.server.ThreadingHTTPServer):
        request_queue_size = 128
        daemon_threads = True
        allow_reuse_address = True

    use_prewarm = (
        prewarm is not None
        and not prewarm.closed
        and prewarm.width == width
        and prewarm.height == height
        and prewarm.browser_proc.poll() is None
    )
    if use_prewarm and prewarm is not None:
        server = prewarm.server
        port = prewarm.port
        profile_dir = prewarm.profile_dir
        browser_procs: list[subprocess.Popen] = [prewarm.browser_proc]

        def _dispatch_plan(req: http.server.BaseHTTPRequestHandler, query: dict) -> None:
            shard_id = int(query.get("shard", ["0"])[0])
            ranges = state["ranges"]
            if shard_id < 0 or shard_id >= len(ranges):
                req.send_response(404)
                req.send_header("Content-Length", "0")
                req.end_headers()
                return
            f_start, f_end = ranges[shard_id]
            body = json.dumps({
                "totalFrames": state["meta"]["totalFrames"],
                "loop": state["loop"],
                "frameStart": f_start,
                "frameEnd": f_end,
                "shard": shard_id,
                "transport": "webcodecs" if use_webcodecs else "raw",
                "bitrate": webcodecs_bitrate,
            }).encode("utf-8")
            req.send_response(200)
            req.send_header("Content-Type", "application/json; charset=utf-8")
            req.send_header("Content-Length", str(len(body)))
            req.end_headers()
            req.wfile.write(body)

        def _dispatch_post(req: http.server.BaseHTTPRequestHandler) -> None:
            try:
                Handler.handle_post(req)  # type: ignore[arg-type]
            except Exception as exc:
                state["error"] = str(exc)
                state["done"].set()
                req.send_error(500, "Unable to process stage data")

        prewarm.config_payload = config_payload
        prewarm.artwork_data = artwork_data
        prewarm.bundle_js = bundle_js
        prewarm.plan_handler[0] = _dispatch_plan
        prewarm.post_handler[0] = _dispatch_post
        t0 = time.perf_counter()
        prewarm.ready.set()
    else:
        server = _StageHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_port
        server_thread = threading.Thread(
            target=lambda: server.serve_forever(poll_interval=0.02),
            daemon=True,
        )
        server_thread.start()
        profile_dir = Path(tempfile.mkdtemp(prefix="musicscope-stage-"))
        browser_procs = []
        t0 = time.perf_counter()

    def _spawn_browser(shard_id: int) -> subprocess.Popen:
        shard_profile = profile_dir / f"p_{shard_id}"
        shard_profile.mkdir(parents=True, exist_ok=True)
        return subprocess.Popen(
            [
                browser_exe,
                "--headless=new",
                *(["--edge-skip-compat-layer-relaunch"] if Path(browser_exe).name.lower() == "msedge.exe" else []),
                "--disable-gpu",
                "--disable-gpu-vsync",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
                "--disable-backgrounding-occluded-windows",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-mode",
                "--mute-audio",
                f"--user-data-dir={shard_profile}",
                f"--window-size={width},{height}",
                f"http://127.0.0.1:{port}/?shard={shard_id}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    try:
        if not browser_procs:
            browser_procs.append(_spawn_browser(0))
        extra_spawned = False

        # Limit stalled renders without imposing a fixed duration cap on longer loops.
        last_progress = time.perf_counter()
        last_count = 0
        while not state["done"].wait(timeout=0.25):
            if not extra_spawned and state["spawn_shards"].is_set():
                extra_spawned = True
                for idx in range(1, state["num_shards"]):
                    browser_procs.append(_spawn_browser(idx))
            with state_lock:
                written = state["frames_written"]
            if written != last_count:
                last_count = written
                last_progress = time.perf_counter()
            if time.perf_counter() - last_progress > 120:
                raise TimeoutError(f"No stage frames received for 120s after frame {last_count}.")
            for proc in browser_procs:
                if proc.poll() not in (None, 0):
                    raise RuntimeError(f"Headless browser closed unexpectedly ({proc.returncode}).")
        if state["error"]:
            raise RuntimeError(f"Browser stage renderer failed:\n{state['error']}")

        # Terminate browser processes as soon as all shards finish so FFmpeg mux gets full CPU/RAM immediately.
        for proc in browser_procs:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass

        if keyframes_only:
            if not state["keyframes"] or state["frames_written"]:
                raise RuntimeError("Keyframe-only rendering did not complete as expected.")
        else:
            if not state["shards"]:
                raise RuntimeError("No video render shards were started.")
            if state["frames_written"] != state["meta"]["totalFrames"]:
                raise RuntimeError(
                    f"Incomplete stage frame stream ({state['frames_written']}/{state['meta']['totalFrames']})."
                )
            if use_webcodecs:
                concat_spec = "concat:" + "|".join(str(p) for p in state["shard_files"])
                if len(concat_spec) < 3800:
                    h264_input = concat_spec
                else:
                    merged_h264 = profile_dir / "merged.h264"
                    with merged_h264.open("wb") as out_fh:
                        for shard_file in state["shard_files"]:
                            with shard_file.open("rb") as in_fh:
                                shutil.copyfileobj(in_fh, out_fh, length=1024 * 1024)
                    h264_input = str(merged_h264)
                use_pre_aac = False
                audio_proc = state.get("audio_proc")
                audio_m4a = state.get("audio_m4a")
                if audio_proc is not None:
                    try:
                        audio_proc.communicate(timeout=120)
                        use_pre_aac = audio_proc.returncode == 0 and audio_m4a is not None and audio_m4a.is_file()
                    except subprocess.TimeoutExpired:
                        audio_proc.kill()
                        audio_proc.communicate()
                if use_pre_aac and audio_m4a is not None:
                    mux_audio = ["-i", str(audio_m4a), "-c:a", "copy"]
                elif state["audio_args"]:
                    mux_audio = [*state["audio_args"], "-c:a", "aac", "-b:a", audio_bitrate]
                else:
                    mux_audio = ["-an"]
                mux_cmd = [
                    ffmpeg_exe,
                    "-y",
                    "-loglevel", "error",
                    "-fflags", "+genpts",
                    "-r", str(fps),
                    "-f", "h264",
                    "-i", h264_input,
                    *(mux_audio[:2] if use_pre_aac else state["audio_args"]),
                    "-c:v", "copy",
                    "-bsf:v", f"setts=dts=N/({fps}*TB):pts=N/({fps}*TB)",
                    *(mux_audio[2:] if use_pre_aac else (["-c:a", "aac", "-b:a", audio_bitrate] if state["audio_args"] else ["-an"])),
                    "-movflags", "+faststart",
                    str(output_mp4),
                ]
                mux = subprocess.run(mux_cmd, capture_output=True, timeout=120, check=False)
                if mux.returncode != 0:
                    raise RuntimeError(
                        f"FFmpeg H.264 mux exited with {mux.returncode}: "
                        f"{mux.stderr.decode('utf-8', errors='replace')}"
                    )
            else:
                for idx in sorted(state["shards"]):
                    ff_proc: subprocess.Popen = state["shards"][idx]["ffmpeg"]
                    _, stderr_bytes = ff_proc.communicate(timeout=120)
                    if ff_proc.returncode != 0:
                        raise RuntimeError(
                            f"FFmpeg shard {idx} exited with {ff_proc.returncode}: "
                            f"{stderr_bytes.decode('utf-8', errors='replace')}"
                        )
                if state["num_shards"] > 1:
                    concat_list = profile_dir / "concat.txt"
                    concat_list.write_text(
                        "".join(f"file '{p.as_posix()}'\n" for p in state["shard_files"]),
                        encoding="utf-8",
                    )
                    mux_cmd = [
                        ffmpeg_exe,
                        "-y",
                        "-loglevel", "error",
                        "-f", "concat",
                        "-safe", "0",
                        "-i", str(concat_list),
                        *state["audio_args"],
                        "-c:v", "copy",
                        "-c:a", "aac",
                        "-b:a", audio_bitrate,
                        "-movflags", "+faststart",
                        str(output_mp4),
                    ]
                    mux = subprocess.run(mux_cmd, capture_output=True, timeout=120, check=False)
                    if mux.returncode != 0:
                        raise RuntimeError(
                            f"FFmpeg concat mux exited with {mux.returncode}: "
                            f"{mux.stderr.decode('utf-8', errors='replace')}"
                        )
    finally:
        if use_prewarm and prewarm is not None:
            prewarm.closed = True
            prewarm.ready.set()
        server.shutdown()
        server.server_close()
        for proc in browser_procs:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    pass
        audio_proc = state.get("audio_proc")
        if audio_proc is not None and audio_proc.poll() is None:
            audio_proc.kill()
            try:
                audio_proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                pass
        for shard in state["shards"].values():
            fh = shard.get("h264_fh")
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
            enc = shard.get("ffmpeg")
            if enc is not None and enc.poll() is None:
                enc.kill()
                try:
                    enc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    pass
        shutil.rmtree(profile_dir, ignore_errors=True)

    elapsed = time.perf_counter() - t0
    meta = state["meta"] or {}
    return {
        "output": str(output_mp4) if not keyframes_only and output_mp4 is not None else None,
        "mode": mode,
        "detected_style": meta.get("detectedStyle"),
        "active_style": meta.get("activeStyle"),
        "bytes": output_mp4.stat().st_size if not keyframes_only and output_mp4 is not None else None,
        "width": width,
        "height": height,
        "fps": fps,
        "frames": state["frames_written"],
        "shards": state["num_shards"],
        "encoder": state["encoder_used"],
        "start": meta.get("start"),
        "duration": meta.get("duration"),
        "drop_time": meta.get("dropTime"),
        "key": theory["key"] if theory else None,
        "active_lanes": meta.get("activeLanes"),
        "harmony_label": meta.get("harmonyLabel"),
        "detected_instruments": meta.get("detectedInstruments"),
        "combined": combined,
        "keyframes_only": keyframes_only,
        "artwork": meta.get("artwork"),
        "atmosphere": meta.get("atmosphere"),
        "banners": meta.get("banners"),
        "keyframes": state["keyframes"],
        "lyrics": {k: v for k, v in lyrics.items() if k not in ("words", "stamp")},
        "arrangement_cues": meta.get("cues"),
        "loop": meta.get("loop"),
        "elapsed_seconds": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a deterministic 60fps Single-Hero Stage MP4 from a MusicScope job.")
    parser.add_argument("--job-dir", required=True, type=Path, help="Path to completed MusicScope job directory.")
    parser.add_argument("--output", type=Path, help="Destination MP4 file path, required unless using --keyframes-only.")
    parser.add_argument("--mode", choices=VALID_MODES, default="rhythmgame", help="Single-hero visual mode.")
    parser.add_argument("--style", choices=VALID_STYLES, default="auto", help="Musical genre style adaptation profile.")
    parser.add_argument("--start", type=float, default=0.0, help="Clip start timestamp in seconds.")
    parser.add_argument("--duration", type=float, default=20.0, help="Clip duration in seconds.")
    parser.add_argument("--key", help='Override the detected key, e.g. "Bb Major" or "F# minor".')
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--deconstruct", action="store_true", help="Build up a chorus from the audible stems.")
    action.add_argument("--combined", action="store_true", help="Open with the layer build, then play the best full-mix highlight.")
    action.add_argument("--full-song", action="store_true", help="Render the entire song from 0s to end with all active tracks enabled simultaneously.")
    parser.add_argument("--deconstruct-bars", type=int, default=0, help="Loop length in bars (0: two below 105 BPM, four otherwise).")
    parser.add_argument("--lyrics", type=Path, default=None, help="Optional synchronized LRC sidecar. Matching files are discovered automatically.")
    parser.add_argument("--bg-image", type=Path, default=None, help="Optional background photo or artwork.")
    parser.add_argument("--bg-vinyl", choices=VALID_VINYL_MODES, default="auto", help="Control the subtle vinyl backdrop.")
    parser.add_argument(
        "--instruments",
        choices=VALID_INSTRUMENT_MODES,
        default="auto",
        help="Multi-instrument 6-stem + YourMT3+ transcription mode (auto uses cache, on computes if missing, off disables).",
    )
    parser.add_argument(
        "--quality",
        choices=VALID_QUALITIES,
        default="high",
        help="Video encoding quality preset (high=CRF 17 master, balanced=CRF 21 sharing, lite=CRF 24 compact).",
    )
    parser.add_argument(
        "--auto-highlight",
        type=float,
        default=0.0,
        help="Automatically pick the strongest Build-up -> Chorus Drop window of this duration (seconds).",
    )
    parser.add_argument("--width", type=int, default=1920, help="Video width in pixels.")
    parser.add_argument("--height", type=int, default=1080, help="Video height in pixels.")
    parser.add_argument("--fps", type=int, default=60, help="Video frame rate.")
    parser.add_argument("--workers", type=int, default=0, help="Parallel render shards (0 = auto).")
    parser.add_argument("--encoder", choices=VALID_ENCODERS, default="auto", help="Video encoder (auto prefers h264_nvenc).")
    parser.add_argument("--renderer", choices=VALID_RENDERERS, default="auto", help="Stage renderer backend (auto prefers native GPU NVENC).")
    parser.add_argument("--keyframes-dir", type=Path, default=None, help="Optional directory to save keyframe PNGs.")
    parser.add_argument("--keyframes-only", action="store_true", help="Save keyframes without encoding a video. Requires --keyframes-dir.")
    parser.add_argument("--style-showcase", action="store_true", help="Also export 4 genre-style comparison PNGs.")
    args = parser.parse_args()
    if args.keyframes_only and args.keyframes_dir is None:
        parser.error("--keyframes-only requires --keyframes-dir")
    if not args.keyframes_only and args.output is None:
        parser.error("--output is required unless --keyframes-only is used")

    clip_start = 0.0 if args.full_song else args.start
    clip_duration = 1e6 if args.full_song else args.duration
    clip_highlight = 0.0 if args.full_song else args.auto_highlight

    summary = render_stage_video(
        job_dir=args.job_dir,
        output_mp4=args.output,
        mode=args.mode,
        style=args.style,
        start=clip_start,
        duration=clip_duration,
        auto_highlight=clip_highlight,
        width=args.width,
        height=args.height,
        fps=args.fps,
        keyframes_dir=args.keyframes_dir,
        capture_style_showcase=args.style_showcase,
        key=args.key,
        deconstruct=args.deconstruct,
        deconstruct_bars=args.deconstruct_bars,
        combined=args.combined,
        lyrics_path=args.lyrics,
        bg_image=args.bg_image,
        bg_vinyl=args.bg_vinyl,
        keyframes_only=args.keyframes_only,
        instruments_mode=args.instruments,
        quality=args.quality,
        workers=args.workers,
        encoder=args.encoder,
        renderer=args.renderer,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
