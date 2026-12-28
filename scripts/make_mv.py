"""End-to-end one-command MusicScope Stage MV generator (all tracks enabled by default)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import multiprocessing as mp
import os
import pickle
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from musicscope import store
from musicscope.audio import decode, peaks
from musicscope.config import DATA, INSTRUMENTS, MODELS, VERSION
from musicscope.legacy_metadata import normalized_review_status
from musicscope.provenance import model_manifest
from render_stage_video import (
    LANE_STEMS,
    QUALITY_PRESETS,
    VALID_ENCODERS,
    VALID_QUALITIES,
    VALID_RENDERERS,
    VALID_STYLES,
    VALID_VINYL_MODES,
    StagePrewarmSession,
    analyze_stems,
    analyze_stems_from_arrays,
    bundle_stage_renderer,
    compute_chords_and_key,
    compute_lyric_words,
    compute_melody_contours,
    load_stage_artwork,
    preload_whisper_cuda,
    render_stage_video,
    start_stage_prewarm,
)
from stage_harmony import decode_chords_from_chroma
from stage_instruments import (
    VALID_SEPARATORS,
    ensure_multi_instrument_analysis,
    ensure_six_stems,
    find_any_six_stem_asset,
    find_htdemucs_6s_ckpt,
    preload_yourmt3_cpu,
    save_roformer_stems,
    select_active_harmony_stems,
)

AUDIO_EXTS = {".mp3", ".flac", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".aiff", ".aif", ".wma"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name).strip(" .")
    return cleaned or "musicscope_mv"


def _find_existing_job(input_sha256: str) -> Path | None:
    DATA.mkdir(parents=True, exist_ok=True)
    for job_file in DATA.glob("*/job.json"):
        try:
            job = json.loads(job_file.read_text(encoding="utf-8"))
            if (
                job.get("input_sha256") == input_sha256
                and job.get("status") == "complete"
                and (job_file.parent / "result.json").is_file()
            ):
                return job_file.parent
        except (OSError, ValueError):
            continue
    return None


def _fast_decode_ram(source: Path, ffmpeg_exe: str, sr: int = 44100) -> tuple[np.ndarray, int]:
    """Decode any audio file directly to stereo float32 RAM via FFmpeg pipe (~0.35s)."""
    proc = subprocess.run(
        [ffmpeg_exe, "-y", "-loglevel", "error", "-i", str(source), "-f", "f32le", "-ac", "2", "-ar", str(sr), "pipe:1"],
        capture_output=True,
        check=True,
    )
    n_floats = (len(proc.stdout) // 8) * 2
    arr = np.frombuffer(proc.stdout[: n_floats * 4], dtype=np.float32).reshape(-1, 2).copy()
    return arr, sr


def _activity_intervals_from_envelope(
    env_vals: list[float] | np.ndarray,
    duration: float,
    *,
    hz: int = 100,
    min_duration: float = 0.12,
    merge_gap: float = 0.18,
) -> list[tuple[float, float]]:
    """Compute exact stem activity intervals directly from 100 Hz RMS envelope (~0.2ms vs 100ms CPU audio scan)."""
    rms = np.asarray(env_vals, dtype=np.float32)
    if not len(rms) or float(rms.max()) < 1e-4:
        return []
    threshold = max(1e-4, float(np.percentile(rms, 95)) * 0.035)
    mask = rms > threshold
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1) / float(hz)
    ends = np.flatnonzero(edges == -1) / float(hz)
    merged: list[list[float]] = []
    for st, en in zip(starts, ends):
        if merged and float(st) - merged[-1][1] <= merge_gap:
            merged[-1][1] = float(en)
        else:
            merged.append([float(st), float(en)])
    return [(s, min(e, duration) - s) for s, e in merged if min(e, duration) - s >= min_duration]


def _run_fast_roformer_pipeline(
    job: dict,
    folder: Path,
    requested_device: str,
    *,
    separator: str = "auto",
    lyrics_path: Path | None = None,
    prewarm_opts: dict | None = None,
    instruments_mode: str = "auto",
    combined: bool = False,
    persistent_cache: dict[str, Any] | None = None,
    no_web_cache: bool = False,
    predecoded: dict[str, Any] | None = None,
) -> tuple[dict, dict | None, dict, threading.Thread | None, StagePrewarmSession | None, object]:
    """Single-pass 6-stem analysis with GPU-resident stages and concurrent GPU/CPU execution."""
    started = time.perf_counter()
    master_path = folder / "original.wav" if (folder / "original.wav").is_file() else (folder / "input")
    prewarm_box: list[StagePrewarmSession | None] = [None]
    gpu_prewarm_box: list[object] = [None]

    def _decode_and_prewarm() -> tuple[np.ndarray, int, tuple[bytes | None, str], str]:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        if predecoded is not None:
            y_loc = predecoded["y"]
            sr_loc = predecoded["sr"]
            art_loc = predecoded["artwork"]
            bun_loc = predecoded["bundle_js"]
            if predecoded.get("gpu_prewarm") is not None:
                gpu_prewarm_box[0] = predecoded["gpu_prewarm"]
                return y_loc, sr_loc, art_loc, bun_loc
        else:
            print("      [fast] Decoding audio to RAM...", flush=True)
            with ThreadPoolExecutor(max_workers=3) as sub_pool:
                fut_dec = sub_pool.submit(_fast_decode_ram, folder / "input", ffmpeg_exe)
                fut_art = sub_pool.submit(load_stage_artwork, folder, None, ffmpeg_exe)
                fut_bun = sub_pool.submit(bundle_stage_renderer)
                y_loc, sr_loc = fut_dec.result()
                art_loc = fut_art.result()
                bun_loc = fut_bun.result()
        if prewarm_opts:
            dur_loc = len(y_loc) / sr_loc
            peak_loc = float(np.max(np.abs(y_loc))) if len(y_loc) else 1.0
            gain_loc = min(1.0, 0.85 / max(peak_loc, 1e-6))
            want_gpu_rend = bool(prewarm_opts.get("prefer_gpu_renderer"))
            gpu_sess = None
            if want_gpu_rend:
                try:
                    import stage_node_bridge as _snb
                    if _snb.has_nvenc_pyav():
                        _, _, audio_br = QUALITY_PRESETS.get(str(prewarm_opts.get("quality", "balanced")), QUALITY_PRESETS["balanced"])
                        if persistent_cache is not None and persistent_cache.get("external_stage3_worker"):
                            # Stage 3 worker process owns persistent NodeSceneSession; only pre-encode per-song AAC here.
                            if prewarm_opts.get("preencode_aac"):
                                gpu_sess = _snb.AudioPreencodeJob(ffmpeg_exe, master_path, dur_loc, gain_loc, audio_br)
                        else:
                            p_node = persistent_cache.get("node_session") if persistent_cache is not None else None
                            if persistent_cache is not None and p_node is None:
                                p_node = _snb.NodeSceneSession(bun_loc)
                                persistent_cache["node_session"] = p_node
                            gpu_sess = _snb.start_gpu_prewarm(
                                bundle_js=bun_loc,
                                master_audio=master_path if prewarm_opts.get("preencode_aac") else None,
                                master_gain=gain_loc,
                                duration=dur_loc,
                                audio_bitrate=audio_br,
                                ffmpeg_exe=ffmpeg_exe,
                                persistent_node=p_node,
                            )
                except Exception:
                    gpu_sess = None
            if gpu_sess is not None:
                gpu_prewarm_box[0] = gpu_sess
            else:
                prewarm_box[0] = start_stage_prewarm(
                    width=int(prewarm_opts["width"]),
                    height=int(prewarm_opts["height"]),
                    bundle_js=bun_loc,
                    artwork_data=art_loc[0] if prewarm_opts.get("use_embedded_artwork") else None,
                    prewarm_workers=int(prewarm_opts.get("prewarm_workers", 0)),
                    master_audio=master_path if prewarm_opts.get("preencode_aac") else None,
                    master_gain=gain_loc,
                    duration=dur_loc,
                    quality=str(prewarm_opts.get("quality", "balanced")),
                )
        return y_loc, sr_loc, art_loc, bun_loc

    # Overlap C-subprocess decode/artwork/esbuild + early Node/AAC prewarm with `import torch`.
    # Do NOT import musicscope.drums (and librosa) here — GPU Stage 2 avoids librosa entirely!
    with ThreadPoolExecutor(max_workers=1) as boot_pool:
        fut_boot = boot_pool.submit(_decode_and_prewarm)
        import torch
        y, sr, artwork, bundle_js = fut_boot.result()
    prewarm: StagePrewarmSession | None = prewarm_box[0]
    gpu_prewarm: object = gpu_prewarm_box[0]

    def _close_prewarms() -> None:
        if prewarm is not None:
            prewarm.close()
        if gpu_prewarm is not None:
            try:
                gpu_prewarm.close()  # type: ignore[attr-defined]
            except Exception:
                pass

    duration = len(y) / sr
    master_peak = float(np.max(np.abs(y))) if len(y) else 1.0
    master_gain = min(1.0, 0.85 / max(master_peak, 1e-6))
    device = ("cuda" if torch.cuda.is_available() else "cpu") if requested_device == "auto" else requested_device
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" and torch.cuda.is_available() else 0.0

    preloaded_stage2: dict[str, object] = {
        "tracker": persistent_cache.get("tracker") if persistent_cache else None,
        "whisper": persistent_cache.get("whisper") if persistent_cache else None,
        "drum_clf": persistent_cache.get("drum_clf") if persistent_cache else None,
    }
    can_preload_cuda_models = device == "cuda" and vram_gb >= 6.0 and separator != "roformer"
    use_gpu_stems = device == "cuda" and separator != "roformer" and find_htdemucs_6s_ckpt(folder) is not None
    batch0_event = threading.Event()
    has_warm_models = bool(persistent_cache and persistent_cache.get("htdemucs") is not None)

    def _preload_stage2_imports() -> None:
        # Pure-CPU warmups (Numba LLVM cache + CPU beat_this/drums) run during htdemucs batch 0
        # (while C++ cuDNN holds zero Python GIL!), whereas CUDA Whisper load waits until batch 0 finishes!
        def _warm_cpu_libs() -> None:
            time.sleep(0.06 if use_gpu_stems else 1.05)
            if not has_warm_models:
                mods = ["torchaudio", "musicscope.analysis", "beat_this.inference", "faster_whisper", "scipy.signal", "scipy.ndimage"]
                if instruments_mode == "on" or combined:
                    mods.extend(["mt3_infer.models.yourmt3.inference_loader", "mt3_infer.adapters.yourmt3"])
                for mod_name in mods:
                    try:
                        importlib.import_module(mod_name)
                    except Exception:
                        pass
                if gpu_prewarm is not None and not (persistent_cache and persistent_cache.get("external_stage3_worker")):
                    try:
                        import stage_gpu_renderer as _sgr
                        _sgr.warmup_numba_kernels()
                    except Exception:
                        pass
            if use_gpu_stems:
                if preloaded_stage2["drum_clf"] is None:
                    try:
                        import stage_gpu_analysis as _sga
                        _sga.warmup_gpu_analysis_kernels()
                        preloaded_stage2["drum_clf"] = _sga.load_gpu_drum_classifier(MODELS, torch.device("cpu"))
                    except Exception:
                        pass
                if can_preload_cuda_models and preloaded_stage2["tracker"] is None:
                    try:
                        from beat_this.inference import Audio2Beats
                        preloaded_stage2["tracker"] = Audio2Beats(checkpoint_path="small0", device="cpu", dbn=False)
                    except Exception:
                        preloaded_stage2["tracker"] = None
            else:
                try:
                    import librosa
                    from musicscope.drums import _ensure_model_path, _get_session
                    _get_session(str(_ensure_model_path(MODELS).resolve()))
                    dummy = np.zeros(22050, dtype=np.float32)
                    librosa.feature.melspectrogram(y=dummy, sr=22050, n_fft=1024, hop_length=256, n_mels=80)
                    c_dummy = np.abs(librosa.cqt(y=dummy[:11025], sr=11025, hop_length=220, fmin=65.4, n_bins=60, bins_per_octave=12))
                    librosa.decompose.hpss(c_dummy, kernel_size=5)
                except Exception:
                    pass

        def _warm_cuda_models() -> None:
            if not can_preload_cuda_models:
                return
            if use_gpu_stems:
                batch0_event.wait(timeout=4.0)
                if preloaded_stage2["whisper"] is None:
                    # Lightweight adaptive fast-base preload (0.24s, auto-upgrades to small for CJK/low-rel).
                    preloaded_stage2["whisper"] = preload_whisper_cuda(prefer_fast_base=True)
            else:
                time.sleep(1.05)
                if preloaded_stage2["tracker"] is None:
                    try:
                        from beat_this.inference import Audio2Beats
                        preloaded_stage2["tracker"] = Audio2Beats(checkpoint_path="small0", device="cuda", dbn=False)
                    except Exception:
                        preloaded_stage2["tracker"] = None
                if preloaded_stage2["whisper"] is None:
                    preloaded_stage2["whisper"] = preload_whisper_cuda()

        with ThreadPoolExecutor(max_workers=2) as pre_pool:
            f_cpu = pre_pool.submit(_warm_cpu_libs)
            f_gpu = pre_pool.submit(_warm_cuda_models)
            f_cpu.result()
            f_gpu.result()

    t_sep = time.perf_counter()
    model_return_box: list[Any] | None = [] if persistent_cache is not None else None
    try:
        with ThreadPoolExecutor(max_workers=1) as imp_pool:
            fut_imports = imp_pool.submit(_preload_stage2_imports)
            print(f"      [fast] Running 6-stem separation ({separator})...", flush=True)
            sep_out = ensure_six_stems(
                folder,
                separator=separator,
                allow_compute=True,
                mix_audio=(y, sr),
                return_audio=True,
                return_gpu=use_gpu_stems,
                write_wavs=False,
                batch0_event=batch0_event,
                cached_model=persistent_cache.get("htdemucs") if persistent_cache else None,
                return_model_box=model_return_box,
            )
            batch0_event.set()
            manifest, six_ram = sep_out if isinstance(sep_out, tuple) else (sep_out, None)
            fut_imports.result()
            if persistent_cache is not None and model_return_box:
                persistent_cache["htdemucs"] = model_return_box[0]
    except Exception:
        preloaded_stage2.clear()
        _close_prewarms()
        raise
    from musicscope.analysis import activity_intervals, beat_position, infer_grid
    from beat_this.inference import Audio2Beats
    orig_mono = y.mean(axis=1) if y.ndim == 2 else y
    sep_used = manifest.get("separator", "htdemucs_6s") if manifest else "unknown"
    print(f"      [fast] 6-stem separation ({sep_used}) finished in {time.perf_counter() - t_sep:.2f}s", flush=True)

    if manifest is None:
        _close_prewarms()
        raise RuntimeError("6-stem separation assets not available for fast pipeline.")

    stems_6s = folder / "stems_6s"
    stems_meta = manifest.get("stems", {})
    drums_rel = float(stems_meta.get("drums", {}).get("relRms", 0.0))
    piano_rel = float(stems_meta.get("piano", {}).get("relRms", 0.0))
    # Suppress faint piano-hammer bleed that separators leak into drums on solo piano tracks.
    suppress_drums = drums_rel < 0.16 and piano_rel > 0.45 and drums_rel < piano_rel * 0.25

    six_gpu: dict[str, Any] | None = manifest.pop("_gpu_stems", None)
    orig_mono_gpu = manifest.pop("_orig_mono_gpu", None)
    pre_stem_envs = manifest.get("_envelopes")
    pre_orig_env = manifest.get("_orig_env")
    orig_audio_for_bg = y

    # -----------------------------------------------------------------------
    # FAST GPU-RESIDENT STAGE 2 PATH (zero CPU stem copy, zero librosa/ONNX!)
    # -----------------------------------------------------------------------
    if six_gpu is not None and device == "cuda":
        import stage_gpu_analysis as sga
        import torchaudio

        t_ov = time.perf_counter()
        n_samples = min(int(t_st.shape[-1]) for t_st in six_gpu.values())
        orig_env_np, orig_rms, orig_p95 = pre_orig_env

        # Single burst of tiny GPU ops (~40ms total): other_gpu, peaks, spectral profiles, all resamples.
        with torch.inference_mode():
            other_gpu = torch.clamp(
                six_gpu["guitar"][:, :n_samples].float()
                + six_gpu["piano"][:, :n_samples].float()
                + six_gpu["other"][:, :n_samples].float(),
                -1.0,
                1.0,
            ).half()
            four_gpu: dict[str, torch.Tensor] = {
                "vocals": six_gpu["vocals"][:, :n_samples],
                "drums": torch.zeros((2, n_samples), device=other_gpu.device, dtype=torch.float16) if suppress_drums else six_gpu["drums"][:, :n_samples],
                "bass": six_gpu["bass"][:, :n_samples],
                "other": other_gpu,
            }
            gpu_peaks_map: dict[str, list[float]] = {
                k: sga.gpu_waveform_peaks(four_gpu[k], 3000) for k in ("vocals", "drums", "bass", "other")
            }
            gpu_orig_peaks = sga.gpu_waveform_peaks(orig_mono_gpu, 3000) if orig_mono_gpu is not None else []
            hop_100 = max(1, round(sr / 100))
            n_env_s = (n_samples // hop_100) * hop_100
            other_e = (other_gpu.float() ** 2).mean(dim=0)
            other_rms = math.sqrt(float(other_e.mean().item())) if n_samples else 0.0
            if n_env_s > 0:
                other_env_t = torch.sqrt(other_e[:n_env_s].view(-1, hop_100).mean(dim=1))
                other_p95 = float(torch.quantile(other_env_t, 0.95).item())
                other_env_np = other_env_t.cpu().numpy().astype(np.float32, copy=False)
            else:
                other_p95 = other_rms
                other_env_np = np.array([other_rms], dtype=np.float32)

        envelopes_gpu: dict[str, list[float]] = {
            "original": np.round(orig_env_np.astype(np.float64), 3).tolist(),
        }
        stats_gpu: dict[str, dict[str, Any]] = {
            "original": {
                "rms": orig_rms, "relRms": 1.0, "p95": orig_p95,
                "activeShare": float(np.mean(orig_env_np > 0.015 * max(orig_p95, 1e-8))),
                "active": True,
            }
        }
        for s_name in LANE_STEMS.values():
            if s_name == "other":
                s_env, s_rms, s_p95 = other_env_np, other_rms, other_p95
            elif s_name == "drums" and suppress_drums:
                s_env = np.zeros_like(orig_env_np)
                s_rms, s_p95 = 0.0, 0.0
            else:
                s_env, s_p95 = pre_stem_envs[s_name]
                s_rms = math.sqrt(float(np.mean(s_env.astype(np.float64) ** 2))) if len(s_env) else 0.0
            s_rel = s_rms / max(orig_rms, 1e-8)
            s_share = float(np.mean(s_env > 0.015 * max(orig_p95, 1e-8))) if len(s_env) else 0.0
            s_act = bool(s_rel >= 0.055 and s_share >= 0.035)
            st_entry: dict[str, Any] = {
                "rms": s_rms, "relRms": s_rel, "p95": s_p95,
                "activeShare": s_share, "active": s_act,
            }
            if s_act and s_name in ("other", "bass"):
                st_entry.update(sga.gpu_spectral_profile(four_gpu[s_name], sr))
            stats_gpu[s_name] = st_entry
            envelopes_gpu[s_name] = np.round(s_env.astype(np.float64), 3).tolist()
        stems_bundle = (envelopes_gpu, master_path, stats_gpu)

        vocals_active = bool(stats_gpu.get("vocals", {}).get("active"))
        drums_active = bool(stats_gpu.get("drums", {}).get("active"))
        run_yourmt3 = (
            instruments_mode == "on"
            or combined
            or (instruments_mode == "auto" and not vocals_active and not drums_active)
        )
        run_whisper_concurrent = vocals_active and vram_gb >= 6.0
        if not vocals_active and preloaded_stage2.get("whisper") is not None and persistent_cache is None:
            preloaded_stage2["whisper"] = None
            torch.cuda.empty_cache()

        act_map = {k: bool(stats_gpu.get(k, {}).get("active")) for k in ("vocals", "drums", "bass", "other")}
        resampled = sga.gpu_resample_stage2(
            four_gpu, sr, act_map,
            orig_mono_gpu=orig_mono_gpu,
            need_vocals_16k=vocals_active,
            need_drums_22k=not suppress_drums,
            need_harmony_cqt=not run_yourmt3,
        )
        harm_y16_gpu_np: np.ndarray | None = None
        if run_yourmt3:
            with torch.inference_mode():
                harm_stems = select_active_harmony_stems(stems_meta)
                hm_t: torch.Tensor | None = None
                for hs in harm_stems:
                    m_t = six_gpu[hs][:, :n_samples].float().mean(dim=0)
                    hm_t = m_t if hm_t is None else (hm_t + m_t)
                if hm_t is not None and hm_t.numel() > 0:
                    hm16 = hm_t if sr == 16000 else torchaudio.functional.resample(hm_t, sr, 16000, lowpass_filter_width=6)
                    harm_y16_gpu_np = hm16.cpu().numpy().astype(np.float32, copy=False)
                else:
                    harm_y16_gpu_np = np.zeros(0, dtype=np.float32)

        # Clean non-clashing CUDA handoff: beat_this runs FIRST (~0.22s), signals beats_ready,
        # then Whisper overlaps cleanly with lightweight drums/melody/chords (~0.30s)!
        beats_ready_gpu = threading.Event()

        def _run_gpu_stage2_main() -> tuple[list[float], list[float], dict | None, list[dict], list[dict], list[dict], dict | None]:
            tracker = preloaded_stage2.pop("tracker", None)
            drum_clf = preloaded_stage2.pop("drum_clf", None)
            cached_ymt = persistent_cache.get("yourmt3") if persistent_cache is not None else None
            ymt_fut = None
            ymt_pool = ThreadPoolExecutor(max_workers=1) if (run_yourmt3 and cached_ymt is None) else None
            try:
                if ymt_pool is not None:
                    ymt_fut = ymt_pool.submit(preload_yourmt3_cpu, folder)
                cuda_dev = torch.device("cuda")
                if tracker is None:
                    tracker = Audio2Beats(checkpoint_path="small0", device="cuda", dbn=False)
                elif str(getattr(tracker, "device", "")) != "cuda":
                    tracker.model.to(cuda_dev)
                    tracker.device = cuda_dev
                    if hasattr(tracker, "spect") and hasattr(tracker.spect, "to"):
                        tracker.spect.to(cuda_dev)
                if "orig_22k_np" in resampled:
                    raw_beats, raw_downbeats = tracker(resampled["orig_22k_np"], 22050)
                else:
                    raw_beats, raw_downbeats = tracker(orig_mono, sr)
                torch.cuda.synchronize()
                if persistent_cache is not None:
                    persistent_cache["tracker"] = tracker
                else:
                    del tracker
                beats_ready_gpu.set()

                b_loc = sorted(set(float(v) for v in raw_beats if 0 <= v < duration))
                db_loc = sorted(set(float(v) for v in raw_downbeats if 0 <= v < duration))

                if not suppress_drums and drums_active and "drums_22k" in resampled:
                    if drum_clf is None:
                        drum_clf = sga.load_gpu_drum_classifier(MODELS, cuda_dev)
                    elif str(getattr(drum_clf, "device", "")) != "cuda":
                        drum_clf.to(cuda_dev)
                        drum_clf.device = cuda_dev
                    if drum_clf is not None:
                        drum_ev = drum_clf.transcribe(resampled["drums_22k"], duration)
                    else:
                        from musicscope.drums import transcribe_drums as _td_fb
                        drum_ev = _td_fb(resampled["drums_22k"].cpu().numpy(), 22050, MODELS)
                else:
                    drum_ev = []
                if persistent_cache is not None and drum_clf is not None:
                    persistent_cache["drum_clf"] = drum_clf
                else:
                    del drum_clf

                mel_loc, hbars_loc = sga.gpu_melody_contours_and_harmony(
                    resampled, stats_gpu, hz=100, skip_harmony_cqt=run_yourmt3,
                )
                g_pre, _ = infer_grid(b_loc, db_loc)
                bpm_pre = float(60 / np.median(np.diff(b_loc))) if len(b_loc) > 1 else None
                active_pre = [name for name in LANE_STEMS.values() if stats_gpu[name]["active"]]
                chroma_loc = sga.gpu_combined_chroma(resampled, duration, active_pre)
                th_loc = decode_chords_from_chroma(
                    chroma_loc,
                    {"duration": duration, "beats": b_loc, "downbeats": db_loc, "grid": g_pre, "bpm": bpm_pre},
                    None,
                )
                multi_loc = None
                if run_yourmt3:
                    preloaded_ymt = ymt_fut.result() if ymt_fut is not None else None
                    ymt_return_box: list[Any] | None = [] if persistent_cache is not None else None
                    multi_loc = ensure_multi_instrument_analysis(
                        folder,
                        allow_compute=True,
                        preloaded_stems=None,
                        preloaded_manifest=manifest,
                        preloaded_model=preloaded_ymt,
                        preloaded_envelopes=pre_stem_envs,
                        preloaded_y16=harm_y16_gpu_np,
                        sample_rate=sr,
                        cached_model=cached_ymt,
                        return_model_box=ymt_return_box,
                        write_cache=not no_web_cache,
                    )
                    if persistent_cache is not None and ymt_return_box:
                        persistent_cache["yourmt3"] = ymt_return_box[0]
                return b_loc, db_loc, multi_loc, drum_ev, mel_loc, hbars_loc, th_loc
            finally:
                beats_ready_gpu.set()
                if ymt_pool is not None:
                    ymt_pool.shutdown(wait=False)

        def _run_whisper_gpu() -> dict:
            pre_w = preloaded_stage2.pop("whisper", None)
            w_cache: dict[str, tuple] | None = None
            if persistent_cache is not None:
                w_cache = persistent_cache.setdefault("whisper_models", {})
            try:
                v16_np = resampled.get("vocals_16k_np")
                # Base (74M) and beat_this (2M) fit easily concurrently on RTX 30/40 without waiting!
                wait_ev = None if (pre_w is not None and pre_w[1] == "base") else beats_ready_gpu
                out_w = compute_lyric_words(
                    folder,
                    envelopes_gpu.get("vocals", []),
                    stem_stats=stats_gpu,
                    lyrics_path=lyrics_path,
                    filename=job["filename"],
                    vocal_audio=(v16_np, 16000) if v16_np is not None else None,
                    preloaded_whisper=pre_w,
                    whisper_cache=w_cache,
                    gpu_ready_event=wait_ev,
                )
                if persistent_cache is not None and pre_w is not None:
                    persistent_cache["whisper"] = pre_w
                return out_w
            finally:
                if persistent_cache is None:
                    del pre_w

        gpu_desc = "beat_this + GPU-drums/melody/chords" + (" + YourMT3+" if run_yourmt3 else "") + (" + Whisper" if run_whisper_concurrent else "")
        print(f"      [fast] Overlapped GPU ({gpu_desc})...", flush=True)
        try:
            with ThreadPoolExecutor(max_workers=2) as ov_pool:
                fut_main = ov_pool.submit(_run_gpu_stage2_main)
                fut_whisp = ov_pool.submit(_run_whisper_gpu) if run_whisper_concurrent else None
                beats, downbeats, multi_inst, events, melodies_pre, harmony_bars_pre, theory_pre = fut_main.result()
                lyrics_pre = fut_whisp.result() if fut_whisp is not None else None
            if vocals_active and lyrics_pre is None:
                lyrics_pre = _run_whisper_gpu()
        except Exception:
            preloaded_stage2.clear()
            _close_prewarms()
            raise
        finally:
            preloaded_stage2.clear()
        print(f"      [fast] Overlapped GPU Stage 2 finished in {time.perf_counter() - t_ov:.2f}s", flush=True)

        # Release per-song GPU tensors immediately. In --no-web-cache mode skip WAV DMA entirely;
        # in pipelined multi-song mode copy int16 stems to CPU synchronously (~30ms) so CUDA is 100% free for song k+1.
        del four_gpu, orig_mono_gpu, resampled, orig_mono
        six_gpu_bg: dict[str, Any] = {}
        other_gpu_bg: Any = None
        six_cpu_i16_ready: dict[str, np.ndarray] | None = None
        other_cpu_i16_ready: np.ndarray | None = None
        if no_web_cache:
            del six_gpu, other_gpu
        elif persistent_cache is not None:
            with torch.inference_mode():
                six_cpu_i16_ready = {
                    k: (torch.clamp(v[:, :n_samples].float(), -1.0, 1.0) * 32767.0).to(torch.int16).t().contiguous().cpu().numpy()
                    for k, v in six_gpu.items()
                }
                other_cpu_i16_ready = (torch.clamp(other_gpu.float(), -1.0, 1.0) * 32767.0).to(torch.int16).t().contiguous().cpu().numpy()
            del six_gpu, other_gpu
        else:
            six_gpu_bg = six_gpu
            other_gpu_bg = other_gpu
            del six_gpu, other_gpu

        tracks: list[dict] = []
        for inst in INSTRUMENTS:
            if inst in ("vocals", "drums", "bass", "other"):
                tracks.append(dict(
                    instrument=inst, available=True,
                    audio_url=f"/api/jobs/{job['id']}/audio/{inst}",
                    method=sep_used, peaks=gpu_peaks_map.get(inst, []),
                ))
            else:
                tracks.append(dict(
                    instrument=inst, available=False, audio_url=None,
                    method="not_separated", peaks=[],
                ))

        grid, signature = infer_grid(beats, downbeats)
        bpm = float(60 / np.median(np.diff(beats))) if len(beats) > 1 else None
        for e in events:
            e.update(id=uuid.uuid4().hex, original=None, beat_position=beat_position(e["timestamp"], beats, grid))
            e["timestamp"] = round(float(e["timestamp"]), 6)
            e["duration"] = round(max(0.0, min(float(e["duration"]), duration - e["timestamp"])), 6)
            e["review_status"] = normalized_review_status(e)
            e["verified"] = e["review_status"] == "accepted"
        events.sort(key=lambda e: (e["timestamp"], e["instrument"], e["event_type"]))
        packages = {name: importlib.metadata.version(name) for name in ["torch", "torchaudio", "beat-this", "numpy"]}
        result = dict(
            schema_version=1, id=job["id"], filename=job["filename"], duration=duration, sample_rate=sr, revision=0,
            bpm=bpm, beats=beats, downbeats=downbeats, time_signature=signature, grid=grid, tracks=tracks, events=events,
            waveform=gpu_orig_peaks, warnings=[],
            provenance=dict(
                engine=VERSION, device=device, separator=sep_used,
                drum_backend=job["drum_backend"], beat_model="beat-this-small0", packages=packages,
                model_artifacts=model_manifest(), input_sha256=job["input_sha256"],
                elapsed_seconds=round(time.perf_counter() - started, 3),
                time_reference="decoded original audio, seconds",
                verified_ground_truth=False,
            ),
        )
        # Keep stage_result lean (strip 3000-element UI peak arrays from Node Scene JSON!)
        stage_result = dict(
            result,
            waveform=[],
            tracks=[dict(t, peaks=[]) for t in tracks],
            events=list(events),
        )

        final_writer: threading.Thread | None = None
        if not no_web_cache:
            def _finalize_gpu_bg_cache() -> None:
                nonlocal six_gpu_bg, other_gpu_bg, six_cpu_i16_ready, other_cpu_i16_ready
                try:
                    if six_cpu_i16_ready is None:
                        with torch.inference_mode():
                            six_cpu_i16 = {
                                k: (torch.clamp(v[:, :n_samples].float(), -1.0, 1.0) * 32767.0).to(torch.int16).t().contiguous().cpu().numpy()
                                for k, v in six_gpu_bg.items()
                            }
                            other_cpu_i16 = (torch.clamp(other_gpu_bg.float(), -1.0, 1.0) * 32767.0).to(torch.int16).t().contiguous().cpu().numpy()
                        six_gpu_bg = {}
                        other_gpu_bg = None
                        torch.cuda.empty_cache()
                    else:
                        six_cpu_i16 = six_cpu_i16_ready
                        other_cpu_i16 = other_cpu_i16_ready
                        six_cpu_i16_ready = None
                        other_cpu_i16_ready = None
                    four_i16 = {
                        "vocals": six_cpu_i16["vocals"],
                        "drums": np.zeros((n_samples, 2), dtype=np.int16) if suppress_drums else six_cpu_i16["drums"],
                        "bass": six_cpu_i16["bass"],
                        "other": other_cpu_i16,
                    }
                    if not result["waveform"]:
                        result["waveform"] = peaks(orig_audio_for_bg)
                    extra_events: list[dict] = []
                    # Compute exact 100 Hz activity intervals directly from envelopes (~0.2ms, zero CPU audio scan!).
                    for inst in ("vocals", "bass", "other"):
                        for st, ln in _activity_intervals_from_envelope(envelopes_gpu.get(inst, []), duration):
                            ev = dict(
                                id=uuid.uuid4().hex, original=None,
                                beat_position=beat_position(st, beats, grid),
                                timestamp=round(float(st), 6),
                                duration=round(max(0.0, min(float(ln), duration - float(st))), 6),
                                instrument=inst, event_type="activity",
                                confidence=None, confidence_kind="none", verified=False,
                                source="heuristic", method="stem-energy-v1",
                            )
                            ev["review_status"] = normalized_review_status(ev)
                            ev["verified"] = ev["review_status"] == "accepted"
                            extra_events.append(ev)
                    if extra_events:
                        merged = list(result["events"]) + extra_events
                        merged.sort(key=lambda e: (e["timestamp"], e["instrument"], e["event_type"]))
                        result["events"] = merged
                    orig_i16 = (np.clip(orig_audio_for_bg, -1.0, 1.0) * 32767.0).astype(np.int16)
                    sf.write(folder / "original.wav", orig_i16, sr, subtype="PCM_16")
                    for name in ("vocals", "drums", "bass", "other"):
                        sf.write(folder / f"{name}.wav", four_i16[name], sr, subtype="PCM_16")
                    stems_dir = folder / "stems_6s"
                    stems_dir.mkdir(parents=True, exist_ok=True)
                    links: dict[str, Path] = {"vocals": folder / "vocals.wav", "bass": folder / "bass.wav"}
                    if not suppress_drums:
                        links["drums"] = folder / "drums.wav"
                    for s_name in ("bass", "drums", "other", "vocals", "guitar", "piano"):
                        dst = stems_dir / f"{s_name}.wav"
                        src_l = links.get(s_name)
                        if src_l is not None and src_l.is_file():
                            try:
                                if dst.exists():
                                    dst.unlink()
                                os.link(src_l, dst)
                                continue
                            except OSError:
                                pass
                        sf.write(dst, six_cpu_i16[s_name], sr, subtype="PCM_16")
                    clean_man = {k: v for k, v in manifest.items() if not str(k).startswith("_")}
                    store.atomic_write(stems_dir / "manifest.json", clean_man)
                    if lyrics_pre is not None and (folder / "vocals.wav").is_file():
                        voc_p = folder / "vocals.wav"
                        saved_lyr = dict(lyrics_pre)
                        saved_lyr["stamp"] = [voc_p.name, voc_p.stat().st_size, voc_p.stat().st_mtime_ns, 100]
                        (folder / "lyrics_words.json").write_text(json.dumps(saved_lyr, ensure_ascii=False, indent=2), encoding="utf-8")
                except Exception:
                    pass

            final_writer = threading.Thread(target=_finalize_gpu_bg_cache, daemon=False)
            final_writer.start()

        multi_instruments_meta: list[dict] = []
        if multi_inst is None and harmony_bars_pre:
            g_rel = float(stems_meta.get("guitar", {}).get("relRms", 0.0))
            p_rel = float(stems_meta.get("piano", {}).get("relRms", 0.0))
            if g_rel >= 0.08 and g_rel >= p_rel * 1.35:
                multi_instruments_meta = [
                    {"id": "guitar", "label": "Guitar", "audioStem": "guitar", "relRms": g_rel, "noteCount": len(harmony_bars_pre)}
                ]
            elif p_rel >= 0.08 and p_rel >= g_rel * 1.35:
                multi_instruments_meta = [
                    {"id": "piano", "label": "Piano", "audioStem": "piano", "relRms": p_rel, "noteCount": len(harmony_bars_pre)}
                ]

        precomputed: dict = {
            "result_data": stage_result,
            "multi_inst": multi_inst,
            "multi_instruments_meta": multi_instruments_meta,
            "artwork": artwork,
            "bundle_js": bundle_js,
            "stems": stems_bundle,
            "melodies": melodies_pre,
            "harmony_bars": harmony_bars_pre,
            "master_gain": master_gain,
        }
        if theory_pre is not None:
            precomputed["theory"] = theory_pre
        if lyrics_pre is not None:
            precomputed["lyrics"] = lyrics_pre
        return result, multi_inst, precomputed, final_writer, prewarm, gpu_prewarm

    # CPU / BS-RoFormer fallback path (untouched semantics)
    from musicscope.drums import transcribe_drums

    if six_ram is not None:
        six = six_ram
    else:
        def _read_stem(name: str) -> tuple[str, np.ndarray]:
            data, _ = sf.read(stems_6s / f"{name}.wav", dtype="float32", always_2d=True)
            return name, data

        six = {}
        with ThreadPoolExecutor(max_workers=6) as io_pool:
            for name, arr in io_pool.map(_read_stem, ("vocals", "drums", "bass", "guitar", "piano", "other")):
                six[name] = arr

    n_samples = min(arr.shape[0] for arr in six.values())
    other_sum = np.clip(
        six["guitar"][:n_samples] + six["piano"][:n_samples] + six["other"][:n_samples],
        -1.0,
        1.0,
    ).astype(np.float32, copy=False)
    four_audio: dict[str, np.ndarray] = {
        "vocals": six["vocals"][:n_samples],
        "drums": np.zeros((n_samples, 2), dtype=np.float32) if suppress_drums else six["drums"][:n_samples],
        "bass": six["bass"][:n_samples],
        "other": other_sum,
    }

    # Reuse 100 Hz envelopes already computed by ensure_six_stems (~0.04s, zero disk I/O).
    # Drop the cached drums envelope when piano-hammer bleed suppression zeroed out four_audio["drums"].
    pre_stem_envs = manifest.get("_envelopes")
    if suppress_drums and isinstance(pre_stem_envs, dict) and "drums" in pre_stem_envs:
        pre_stem_envs = {k: v for k, v in pre_stem_envs.items() if k != "drums"}
    pre_orig_env = manifest.get("_orig_env")
    stems_bundle = analyze_stems_from_arrays(
        y[:n_samples],
        four_audio,
        sr,
        master_path,
        preloaded_orig_env=pre_orig_env,
        preloaded_stem_envs=pre_stem_envs,
    )
    orig_audio_for_bg = y

    beats_ready = threading.Event()
    beat_box: dict[str, object] = {}
    vocals_active = bool(stems_bundle[2].get("vocals", {}).get("active"))
    drums_active = bool(stems_bundle[2].get("drums", {}).get("active"))
    # Run YourMT3+ automatically for expanded instrumental/orchestral pieces (splitting Piano/Violin/Cello/Winds)
    # and --combined Act 1 builds; on 4-lane band songs use fast 6-stem energy + in-RAM 50 Hz CQT (~0.3s vs ~6s).
    run_yourmt3 = (
        instruments_mode == "on"
        or combined
        or (instruments_mode == "auto" and not vocals_active and not drums_active)
    )
    run_whisper_concurrent = vocals_active and device == "cuda" and vram_gb >= 6.0

    def _prep_harm_y16() -> np.ndarray:
        harm_stems = select_active_harmony_stems(stems_meta)
        hm: np.ndarray | None = None
        for s_name in harm_stems:
            arr = six[s_name]
            mono = arr.mean(axis=1) if arr.ndim == 2 else arr
            hm = mono.copy() if hm is None else (hm + mono[: len(hm)])
        if hm is None or not len(hm):
            return np.zeros(0, dtype=np.float32)
        if sr == 16000:
            return hm.astype(np.float32, copy=False)
        from scipy.signal import resample_poly
        g = math.gcd(int(sr), 16000)
        return resample_poly(hm, 16000 // g, int(sr) // g).astype(np.float32, copy=False)

    def _transcribe_drums_fast() -> list[dict]:
        drums_mono = four_audio["drums"].mean(axis=1)
        if sr == 44100:
            from scipy.signal import resample_poly
            # Exact 2:1 polyphase decimation skips librosa's slow resample inside musicscope.drums.
            drums_22k = resample_poly(drums_mono, 1, 2).astype(np.float32, copy=False)
            return transcribe_drums(drums_22k, 22050, MODELS)
        return transcribe_drums(drums_mono, sr, MODELS)

    if not vocals_active and preloaded_stage2.get("whisper") is not None:
        # Release preloaded Whisper VRAM before YourMT3+ runs on instrumental tracks.
        preloaded_stage2["whisper"] = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _run_gpu_tasks() -> tuple[list[float], list[float], dict | None]:
        tracker = preloaded_stage2.pop("tracker", None)
        if run_yourmt3:
            # Overlap CPU YourMT3+ stripped BF16 load + 16 kHz harmony resample with GPU beat_this.
            with ThreadPoolExecutor(max_workers=2) as ymt_prep_pool:
                fut_ymt_cpu = ymt_prep_pool.submit(preload_yourmt3_cpu, folder)
                fut_y16 = ymt_prep_pool.submit(_prep_harm_y16)
                try:
                    if tracker is None:
                        tracker = Audio2Beats(checkpoint_path="small0", device=device, dbn=False)
                    raw_beats, raw_downbeats = tracker(orig_mono, sr)
                    del tracker
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    b = sorted(set(float(v) for v in raw_beats if 0 <= v < duration))
                    db = sorted(set(float(v) for v in raw_downbeats if 0 <= v < duration))
                    beat_box["beats"] = b
                    beat_box["downbeats"] = db
                finally:
                    beats_ready.set()
                preloaded_ymt = fut_ymt_cpu.result()
                harm_y16 = fut_y16.result()
            multi = ensure_multi_instrument_analysis(
                folder,
                allow_compute=True,
                preloaded_stems=six,
                preloaded_manifest=manifest,
                preloaded_model=preloaded_ymt,
                preloaded_envelopes=pre_stem_envs,
                preloaded_y16=harm_y16,
                sample_rate=sr,
            )
            return b, db, multi
        try:
            if tracker is None:
                tracker = Audio2Beats(checkpoint_path="small0", device=device, dbn=False)
            raw_beats, raw_downbeats = tracker(orig_mono, sr)
            del tracker
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            b = sorted(set(float(v) for v in raw_beats if 0 <= v < duration))
            db = sorted(set(float(v) for v in raw_downbeats if 0 <= v < duration))
            beat_box["beats"] = b
            beat_box["downbeats"] = db
        finally:
            beats_ready.set()
        return b, db, None

    def _run_whisper_task() -> dict:
        pre_w = preloaded_stage2.pop("whisper", None)
        try:
            return compute_lyric_words(
                folder,
                stems_bundle[0].get("vocals", []),
                stem_stats=stems_bundle[2],
                lyrics_path=lyrics_path,
                filename=job["filename"],
                vocal_audio=(four_audio["vocals"], sr),
                preloaded_whisper=pre_w,
                gpu_ready_event=beats_ready,
            )
        finally:
            del pre_w

    bg_writer_box: list[threading.Thread | None] = [None]

    def _persist_stems_only() -> None:
        try:
            sf.write(folder / "original.wav", orig_audio_for_bg, sr, "PCM_16")
            for name in ("vocals", "drums", "bass", "other"):
                sf.write(folder / f"{name}.wav", four_audio[name], sr, "PCM_16")
            if six_ram is not None:
                links: dict[str, Path] = {
                    "vocals": folder / "vocals.wav",
                    "bass": folder / "bass.wav",
                }
                if not suppress_drums:
                    links["drums"] = folder / "drums.wav"
                save_roformer_stems(folder, manifest, six, sr, link_from=links, max_workers=1)
        except Exception:
            pass

    def _run_cpu_tasks() -> tuple[list[dict], list[dict], list[dict], list[dict], dict | None]:
        # With librosa + drum ONNX pre-warmed in Stage 1, run drums + parallel melody + chords concurrently.
        # Defer UI-only waveform peaks and stem activity intervals to the background cache writer (~1.1s saved).
        with ThreadPoolExecutor(max_workers=3) as cpu_pool:
            fut_drums = cpu_pool.submit(_transcribe_drums_fast) if not suppress_drums else None
            fut_mel = cpu_pool.submit(
                compute_melody_contours,
                folder,
                stem_stats=stems_bundle[2],
                skip_harmony_cqt=run_yourmt3,
                preloaded_stems=four_audio,
                sample_rate=sr,
                parallel=True,
            )
            theory_pre: dict | None = None
            if beats_ready.wait(timeout=30.0) and "beats" in beat_box:
                b_pre = beat_box["beats"]
                db_pre = beat_box["downbeats"]
                g_pre, _ = infer_grid(b_pre, db_pre)
                bpm_pre = float(60 / np.median(np.diff(b_pre))) if len(b_pre) > 1 else None
                active_pre = [name for name in LANE_STEMS.values() if stems_bundle[2][name]["active"]]
                theory_pre = compute_chords_and_key(
                    folder,
                    {"duration": duration, "beats": b_pre, "downbeats": db_pre, "grid": g_pre, "bpm": bpm_pre},
                    None,
                    active_stems=active_pre,
                    preloaded_stems=four_audio,
                    sample_rate=sr,
                    parallel=False,
                )
            melodies_pre, harmony_bars_pre = fut_mel.result()
            drum_events = fut_drums.result() if fut_drums is not None else []
            tracks_stub: list[dict] = []
            for inst in INSTRUMENTS:
                if inst in four_audio:
                    tracks_stub.append(dict(
                        instrument=inst, available=True,
                        audio_url=f"/api/jobs/{job['id']}/audio/{inst}",
                        method=sep_used, peaks=[],
                    ))
                else:
                    tracks_stub.append(dict(
                        instrument=inst, available=False, audio_url=None,
                        method="not_separated", peaks=[],
                    ))
            writer = threading.Thread(target=_persist_stems_only, daemon=False)
            writer.start()
            bg_writer_box[0] = writer
            return tracks_stub, list(drum_events), melodies_pre, harmony_bars_pre, theory_pre

    t_ov = time.perf_counter()
    gpu_desc = "beat_this" + (" + YourMT3+" if run_yourmt3 else "") + (" + Whisper" if run_whisper_concurrent else "")
    print(f"      [fast] Overlapped GPU ({gpu_desc}) & in-RAM CPU prep...", flush=True)
    try:
        with ThreadPoolExecutor(max_workers=3) as overlap_pool:
            fut_gpu = overlap_pool.submit(_run_gpu_tasks)
            fut_cpu = overlap_pool.submit(_run_cpu_tasks)
            fut_whisper = overlap_pool.submit(_run_whisper_task) if run_whisper_concurrent else None
            beats, downbeats, multi_inst = fut_gpu.result()
            tracks, events, melodies_pre, harmony_bars_pre, theory_pre = fut_cpu.result()
            lyrics_pre = fut_whisper.result() if fut_whisper is not None else None
        if vocals_active and lyrics_pre is None:
            lyrics_pre = _run_whisper_task()
    except Exception:
        preloaded_stage2.clear()
        if prewarm is not None:
            prewarm.close()
        raise
    finally:
        preloaded_stage2.clear()
    print(f"      [fast] Overlapped AI + CPU prep finished in {time.perf_counter() - t_ov:.2f}s", flush=True)

    del orig_mono
    grid, signature = infer_grid(beats, downbeats)
    bpm = float(60 / np.median(np.diff(beats))) if len(beats) > 1 else None
    for e in events:
        e.update(id=uuid.uuid4().hex, original=None, beat_position=beat_position(e["timestamp"], beats, grid))
        e["timestamp"] = round(float(e["timestamp"]), 6)
        e["duration"] = round(max(0.0, min(float(e["duration"]), duration - e["timestamp"])), 6)
        e["review_status"] = normalized_review_status(e)
        e["verified"] = e["review_status"] == "accepted"
    events.sort(key=lambda e: (e["timestamp"], e["instrument"], e["event_type"]))
    packages = {name: importlib.metadata.version(name) for name in ["torch", "torchaudio", "librosa", "beat-this", "numpy"]}
    result = dict(
        schema_version=1, id=job["id"], filename=job["filename"], duration=duration, sample_rate=sr, revision=0,
        bpm=bpm, beats=beats, downbeats=downbeats, time_signature=signature, grid=grid, tracks=tracks, events=events,
        waveform=[], warnings=[],
        provenance=dict(
            engine=VERSION, device=device, separator=sep_used,
            drum_backend=job["drum_backend"], beat_model="beat-this-small0", packages=packages,
            model_artifacts=model_manifest(), input_sha256=job["input_sha256"],
            elapsed_seconds=round(time.perf_counter() - started, 3),
            time_reference="decoded original audio, seconds",
            verified_ground_truth=False,
        ),
    )
    # Isolated snapshot for Stage 3 JSON serialization while _finalize_bg_cache enriches result for disk cache.
    stage_result = dict(result, tracks=[dict(t) for t in tracks], events=list(events))

    bg_writer = bg_writer_box[0]

    def _finalize_bg_cache() -> None:
        try:
            # Populate full web-UI waveform peaks and stem activity intervals off the render critical path.
            result["waveform"] = peaks(orig_audio_for_bg)
            extra_events: list[dict] = []
            for tr in result["tracks"]:
                inst = tr.get("instrument")
                if inst in four_audio:
                    arr = four_audio[inst]
                    tr["peaks"] = peaks(arr)
                    if inst != "drums":
                        for st, ln in activity_intervals(arr.mean(axis=1), sr):
                            ev = dict(
                                id=uuid.uuid4().hex, original=None,
                                beat_position=beat_position(st, beats, grid),
                                timestamp=round(float(st), 6),
                                duration=round(max(0.0, min(float(ln), duration - float(st))), 6),
                                instrument=inst, event_type="activity",
                                confidence=None, confidence_kind="none", verified=False,
                                source="heuristic", method="stem-energy-v1",
                            )
                            ev["review_status"] = normalized_review_status(ev)
                            ev["verified"] = ev["review_status"] == "accepted"
                            extra_events.append(ev)
            if extra_events:
                merged = list(result["events"]) + extra_events
                merged.sort(key=lambda e: (e["timestamp"], e["instrument"], e["event_type"]))
                result["events"] = merged
            if bg_writer is not None:
                bg_writer.join()
            else:
                _persist_stems_only()
            if lyrics_pre is not None and (folder / "vocals.wav").is_file():
                voc_p = folder / "vocals.wav"
                saved_lyr = dict(lyrics_pre)
                saved_lyr["stamp"] = [voc_p.name, voc_p.stat().st_size, voc_p.stat().st_mtime_ns, 100]
                (folder / "lyrics_words.json").write_text(json.dumps(saved_lyr, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    final_writer = threading.Thread(target=_finalize_bg_cache, daemon=False)
    final_writer.start()

    # On 4-lane band tracks where YourMT3+ is skipped, derive the primary harmony instrument label directly
    # from the 6-stem separator's isolated guitar vs piano stem energies.
    multi_instruments_meta: list[dict] = []
    if multi_inst is None and harmony_bars_pre:
        g_rel = float(stems_meta.get("guitar", {}).get("relRms", 0.0))
        p_rel = float(stems_meta.get("piano", {}).get("relRms", 0.0))
        if g_rel >= 0.08 and g_rel >= p_rel * 1.35:
            multi_instruments_meta = [
                {"id": "guitar", "label": "Guitar", "audioStem": "guitar", "relRms": g_rel, "noteCount": len(harmony_bars_pre)}
            ]
        elif p_rel >= 0.08 and p_rel >= g_rel * 1.35:
            multi_instruments_meta = [
                {"id": "piano", "label": "Piano", "audioStem": "piano", "relRms": p_rel, "noteCount": len(harmony_bars_pre)}
            ]

    precomputed: dict = {
        "result_data": stage_result,
        "multi_inst": multi_inst,
        "multi_instruments_meta": multi_instruments_meta,
        "artwork": artwork,
        "bundle_js": bundle_js,
        "stems": stems_bundle,
        "melodies": melodies_pre,
        "harmony_bars": harmony_bars_pre,
        "master_gain": master_gain,
    }
    if theory_pre is not None:
        precomputed["theory"] = theory_pre
    if lyrics_pre is not None:
        precomputed["lyrics"] = lyrics_pre
    return result, multi_inst, precomputed, final_writer, prewarm, gpu_prewarm


def ensure_analyzed_job(
    audio_path: Path,
    *,
    device: str = "auto",
    use_fast_roformer: bool = True,
    separator: str = "auto",
    lyrics_path: Path | None = None,
    prewarm_opts: dict | None = None,
    instruments_mode: str = "auto",
    combined: bool = False,
    persistent_cache: dict[str, Any] | None = None,
    no_web_cache: bool = False,
    predecoded: dict[str, Any] | None = None,
) -> tuple[Path, dict | None, threading.Thread | None, StagePrewarmSession | None, object]:
    if predecoded is not None and predecoded.get("existing") is not None:
        existing = predecoded["existing"]
        print(f"[1/3] Reusing cached MusicScope analysis: {existing.name}", flush=True)
        return existing, None, None, None, None

    if not no_web_cache:
        file_hash = predecoded["file_hash"] if (predecoded is not None and "file_hash" in predecoded) else _sha256_file(audio_path)
        existing = _find_existing_job(file_hash)
        if existing is not None:
            print(f"[1/3] Reusing cached MusicScope analysis: {existing.name}", flush=True)
            return existing, None, None, None, None
    else:
        file_hash = ""

    if predecoded is not None and predecoded.get("folder") is not None:
        folder = predecoded["folder"]
        job_id = predecoded["job_id"]
    elif no_web_cache:
        job_id = uuid.uuid4().hex
        folder = Path(tempfile.mkdtemp(prefix="musicscope-fastjob-"))
        shutil.copy2(audio_path, folder / "input")
    else:
        job_id = uuid.uuid4().hex
        folder = DATA / job_id
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(audio_path, folder / "input")

    now = datetime.now(timezone.utc).isoformat()
    fast_available = use_fast_roformer and find_any_six_stem_asset(folder)
    job = {
        "id": job_id,
        "filename": audio_path.name,
        "separator": separator if fast_available else "htdemucs",
        "drum_backend": "cnn",
        "device": device,
        "input_sha256": file_hash,
        "status": "running",
        "progress": 0.01,
        "stage": "Preparing analysis",
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    if not no_web_cache:
        store.atomic_write(folder / "job.json", job)
    print(f"[1/3] Running MusicScope analysis for {audio_path.name} ({job_id})...", flush=True)

    precomputed: dict | None = None
    bg_writer: threading.Thread | None = None
    prewarm: StagePrewarmSession | None = None
    gpu_prewarm: object = None
    if fast_available:
        result, _, precomputed, bg_writer, prewarm, gpu_prewarm = _run_fast_roformer_pipeline(
            job,
            folder,
            device,
            separator=separator,
            lyrics_path=lyrics_path,
            prewarm_opts=prewarm_opts,
            instruments_mode=instruments_mode,
            combined=combined,
            persistent_cache=persistent_cache,
            no_web_cache=no_web_cache,
            predecoded=predecoded,
        )
    else:
        from musicscope.pipeline import analyze

        def _progress(pct: float, stage: str) -> None:
            print(f"      {int(pct * 100):3d}%  {stage}", flush=True)
        result = analyze(job, folder, _progress)

    if precomputed is None:
        for event in result.get("events", []):
            event["review_status"] = normalized_review_status(event)
            event["verified"] = event["review_status"] == "accepted"
    job["status"] = "complete"
    job["progress"] = 1.0
    job["stage"] = "Analysis complete"
    job["updated_at"] = datetime.now(timezone.utc).isoformat()

    if not no_web_cache:
        if precomputed is not None:
            prev_writer = bg_writer

            def _persist_all_metadata() -> None:
                if prev_writer is not None:
                    prev_writer.join()
                store.atomic_write(folder / "predictions.json", result)
                store.atomic_write(folder / "result.json", result)
                store.atomic_write(folder / "job.json", job)

            bg_writer = threading.Thread(target=_persist_all_metadata, daemon=False)
            bg_writer.start()
        else:
            store.atomic_write(folder / "predictions.json", result)
            store.atomic_write(folder / "result.json", result)
            store.atomic_write(folder / "job.json", job)
    return folder, precomputed, bg_writer, prewarm, gpu_prewarm


def _predecode_next_song(
    audio_path: Path,
    *,
    prewarm_opts: dict,
    bundle_js: str,
    persistent_node: Any,
    no_web_cache: bool,
) -> dict[str, Any]:
    """Decode audio, extract artwork, and start AAC pre-encode in background while song k runs on CUDA."""
    import imageio_ffmpeg
    import stage_node_bridge as _snb

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    if not no_web_cache:
        file_hash = _sha256_file(audio_path)
        existing = _find_existing_job(file_hash)
        if existing is not None:
            return {"existing": existing, "file_hash": file_hash}
        job_id = uuid.uuid4().hex
        folder = DATA / job_id
        folder.mkdir(parents=True, exist_ok=True)
    else:
        file_hash = ""
        job_id = uuid.uuid4().hex
        folder = Path(tempfile.mkdtemp(prefix="musicscope-fastjob-"))
    shutil.copy2(audio_path, folder / "input")
    with ThreadPoolExecutor(max_workers=2) as sub_pool:
        fut_dec = sub_pool.submit(_fast_decode_ram, folder / "input", ffmpeg_exe)
        fut_art = sub_pool.submit(load_stage_artwork, folder, None, ffmpeg_exe)
        y_loc, sr_loc = fut_dec.result()
        art_loc = fut_art.result()
    dur_loc = len(y_loc) / sr_loc
    peak_loc = float(np.max(np.abs(y_loc))) if len(y_loc) else 1.0
    gain_loc = min(1.0, 0.85 / max(peak_loc, 1e-6))
    gpu_sess = None
    if prewarm_opts.get("prefer_gpu_renderer"):
        _, _, audio_br = QUALITY_PRESETS.get(str(prewarm_opts.get("quality", "balanced")), QUALITY_PRESETS["balanced"])
        if persistent_node is None:
            if prewarm_opts.get("preencode_aac"):
                gpu_sess = _snb.AudioPreencodeJob(ffmpeg_exe, folder / "input", dur_loc, gain_loc, audio_br)
        else:
            gpu_sess = _snb.start_gpu_prewarm(
                bundle_js=bundle_js,
                master_audio=(folder / "input") if prewarm_opts.get("preencode_aac") else None,
                master_gain=gain_loc,
                duration=dur_loc,
                audio_bitrate=audio_br,
                ffmpeg_exe=ffmpeg_exe,
                persistent_node=persistent_node,
            )
    return {
        "existing": None,
        "file_hash": file_hash,
        "job_id": job_id,
        "folder": folder,
        "y": y_loc,
        "sr": sr_loc,
        "artwork": art_loc,
        "bundle_js": bundle_js,
        "gpu_prewarm": gpu_sess,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-command MusicScope Stage V8.0 MV generator (all active tracks enabled simultaneously by default)."
    )
    parser.add_argument("audio", nargs="+", type=Path, help="One or more audio files (.mp3, .flac, .wav, .m4a, .ogg, .aac, .opus).")
    parser.add_argument("--output", type=Path, default=None, help="Explicit output MP4 path.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Destination folder for auto-named MP4.")
    parser.add_argument("--highlight", type=float, default=0.0, help="Render an N-second full-mix highlight instead of the full song.")
    parser.add_argument("--start", type=float, default=None, help="Optional manual clip start time in seconds.")
    parser.add_argument("--duration", type=float, default=None, help="Optional manual clip duration in seconds.")
    parser.add_argument("--combined", action="store_true", help="Optional layer-by-layer Act 1 buildup before the highlight.")
    parser.add_argument("--1080p", dest="hd1080", action="store_true", help="Render at 1920x1080 60fps instead of 1280x720 30fps.")
    parser.add_argument("--width", type=int, default=0, help="Override video width.")
    parser.add_argument("--height", type=int, default=0, help="Override video height.")
    parser.add_argument("--fps", type=int, default=0, help="Override video frame rate.")
    parser.add_argument("--quality", choices=VALID_QUALITIES, default="balanced", help="Encoding preset (default: balanced).")
    parser.add_argument("--style", choices=VALID_STYLES, default="auto", help="Style profile (default: auto).")
    parser.add_argument("--bg-image", type=Path, default=None, help="Optional custom background image.")
    parser.add_argument("--bg-vinyl", choices=VALID_VINYL_MODES, default="auto", help="Vinyl backdrop mode.")
    parser.add_argument("--lyrics", type=Path, default=None, help="Optional LRC sidecar file.")
    parser.add_argument("--key", default=None, help="Optional key override, e.g. 'D Major'.")
    parser.add_argument("--no-multi-instruments", action="store_true", help="Skip 6-stem + YourMT3+ multi-instrument analysis.")
    parser.add_argument("--instruments", choices=("auto", "on", "off"), default="auto", help="YourMT3+ transcription mode (auto runs on expanded instrumentals & --combined).")
    parser.add_argument("--separator", choices=VALID_SEPARATORS, default="auto", help="6-stem separator backend (auto prefers fast htdemucs_6s).")
    parser.add_argument("--workers", type=int, default=0, help="Parallel render shards (0 = auto).")
    parser.add_argument("--encoder", choices=VALID_ENCODERS, default="auto", help="Video encoder (auto prefers h264_nvenc).")
    parser.add_argument("--renderer", choices=VALID_RENDERERS, default="auto", help="Stage renderer backend (auto prefers native GPU NVENC).")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="Compute device for base analysis.")
    parser.add_argument("--no-web-cache", action="store_true", help="Skip writing persistent 238 MB web-UI WAV/JSON cache (pure fast MV export).")
    args = parser.parse_args()

    t_total = time.perf_counter()
    audio_inputs = [p.resolve() for p in args.audio]
    for source in audio_inputs:
        if not source.is_file():
            raise SystemExit(f"Input audio file not found: {source}")
        if source.suffix.lower() not in AUDIO_EXTS:
            raise SystemExit(
                f"Unsupported audio format: {source.suffix}. "
                f"Supported formats: {', '.join(sorted(AUDIO_EXTS))}"
            )
    if len(audio_inputs) > 1 and args.output is not None:
        raise SystemExit("--output can only be used with a single input file; use --output-dir for multi-song batches.")

    width = args.width or (1920 if args.hd1080 else 1280)
    height = args.height or (1080 if args.hd1080 else 720)
    fps = args.fps or (60 if args.hd1080 else 30)
    full_song_mode = not args.combined and args.start is None and args.duration is None and args.highlight <= 0
    auto_workers = args.workers if args.workers > 0 else min(10, max(2, ((os.cpu_count() or 4) * 5) // 8))
    prefer_gpu_renderer = (
        not args.combined
        and args.encoder in ("auto", "nvenc")
        and args.renderer in ("auto", "gpu")
    )
    prewarm_opts = {
        "width": width,
        "height": height,
        "quality": args.quality,
        "use_embedded_artwork": args.bg_image is None,
        "prefer_gpu_renderer": prefer_gpu_renderer,
        "preencode_aac": full_song_mode and (prefer_gpu_renderer or args.encoder in ("auto", "webcodecs")),
        "prewarm_workers": auto_workers if args.encoder in ("auto", "webcodecs") else 0,
    }

    instruments_mode = "off" if args.no_multi_instruments else args.instruments
    no_web_cache = bool(args.no_web_cache)
    use_pipeline = len(audio_inputs) > 1 and prefer_gpu_renderer and not args.combined
    # Keep GPU models + persistent NodeSceneSession hot across songs in multi-song batches.
    persistent_cache: dict[str, Any] | None = {} if len(audio_inputs) > 1 else None

    if args.combined:
        clip_start, clip_duration, clip_highlight = 0.0, 20.0, 0.0
    elif args.start is not None or args.duration is not None:
        clip_start = args.start or 0.0
        clip_duration = args.duration or 25.0
        clip_highlight = 0.0
    elif args.highlight > 0:
        clip_start, clip_duration, clip_highlight = 0.0, args.highlight, args.highlight
    else:
        clip_start, clip_duration, clip_highlight = 0.0, 1e6, 0.0

    def _resolve_output_mp4(audio_path: Path) -> Path:
        if args.output is not None:
            return args.output
        out_dir = args.output_dir or (ROOT / "output")
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = "combined" if args.combined else (f"hl{int(args.highlight)}s" if args.highlight > 0 else "full")
        return out_dir / f"{_safe_filename(audio_path.stem)}_{suffix}_{height}p{fps}.mp4"

    all_summaries: list[dict | None] = [None] * len(audio_inputs)

    try:
        if use_pipeline:
            # GIL-free two-process cross-song pipeline:
            # Main process runs CUDA (Stage 1+2); dedicated zero-torch worker process runs Stage 3 (Node + Numba + NVENC).
            import stage_node_bridge as _snb

            n_total = len(audio_inputs)
            cpu_cnt = os.cpu_count() or 8
            pipe_workers = args.workers if args.workers > 0 else min(12, max(4, cpu_cnt - 4))
            tail_workers = args.workers if args.workers > 0 else min(16, max(4, cpu_cnt))
            bundle_js_pipe = bundle_stage_renderer()
            assert persistent_cache is not None
            persistent_cache["external_stage3_worker"] = True
            persistent_cache["bundle_js"] = bundle_js_pipe

            ipc_dir = Path(tempfile.mkdtemp(prefix="musicscope-pipe-ipc-"))
            mp_ctx = mp.get_context("spawn")
            req_q = mp_ctx.Queue(maxsize=1)
            res_q = mp_ctx.Queue()
            worker_proc = mp_ctx.Process(
                target=_snb._stage3_worker_main,
                args=(req_q, res_q, str(ROOT / "scripts"), str(ROOT / "backend"), bundle_js_pipe),
                daemon=False,
            )
            worker_proc.start()

            bg_writers_all: list[threading.Thread] = []
            inflight_cleanup: dict[int, tuple[object, Path, bool]] = {}
            worker_ready = False
            completed_count = 0

            def _cleanup_song_resources(s_idx: int) -> None:
                rec = inflight_cleanup.pop(s_idx, None)
                if rec is None:
                    return
                aac_obj, jdir_p, del_dir = rec
                if aac_obj is not None:
                    try:
                        aac_obj.close()  # type: ignore[attr-defined]
                    except Exception:
                        pass
                if del_dir:
                    shutil.rmtree(jdir_p, ignore_errors=True)

            def _drain_results(block: bool = False) -> None:
                nonlocal worker_ready, completed_count
                while True:
                    try:
                        msg = res_q.get(timeout=180.0) if block else res_q.get_nowait()
                    except queue.Empty:
                        if block:
                            raise RuntimeError("Stage 3 worker process timed out.")
                        break
                    block = False
                    kind = msg.get("kind")
                    if kind == "ready":
                        worker_ready = True
                    elif kind == "done":
                        s_idx = int(msg["song_idx"])
                        all_summaries[s_idx] = msg["summary"]
                        completed_count += 1
                        _cleanup_song_resources(s_idx)
                    elif kind == "error":
                        raise RuntimeError(f"Stage 3 worker failed on song {msg.get('song_idx')}: {msg.get('error')}")

            predec_fut = None
            predec_pool = ThreadPoolExecutor(max_workers=1)
            try:
                for song_idx, audio_path in enumerate(audio_inputs):
                    _drain_results(block=False)
                    t_song = time.perf_counter()
                    predecoded = predec_fut.result() if predec_fut is not None else None
                    predec_fut = None
                    if song_idx + 1 < n_total and song_idx > 0:
                        predec_fut = predec_pool.submit(
                            _predecode_next_song,
                            audio_inputs[song_idx + 1],
                            prewarm_opts=prewarm_opts,
                            bundle_js=bundle_js_pipe,
                            persistent_node=None,
                            no_web_cache=no_web_cache,
                        )
                    job_dir, precomputed, bg_writer, prewarm, gpu_prewarm = ensure_analyzed_job(
                        audio_path,
                        device=args.device,
                        use_fast_roformer=instruments_mode != "off",
                        separator=args.separator,
                        lyrics_path=args.lyrics,
                        prewarm_opts=prewarm_opts,
                        instruments_mode=instruments_mode,
                        combined=args.combined,
                        persistent_cache=persistent_cache,
                        no_web_cache=no_web_cache,
                        predecoded=predecoded,
                    )
                    if prewarm is not None:
                        prewarm.close()
                    if bg_writer is not None:
                        bg_writers_all.append(bg_writer)
                    if instruments_mode == "on" and (precomputed is None or precomputed.get("multi_inst") is None):
                        print("[2/3] Ensuring 6-stem + YourMT3+ multi-instrument cache...", flush=True)
                        ensure_multi_instrument_analysis(job_dir, allow_compute=True, write_cache=not no_web_cache)
                    if song_idx == 0 and n_total > 1 and predec_fut is None:
                        predec_fut = predec_pool.submit(
                            _predecode_next_song,
                            audio_inputs[1],
                            prewarm_opts=prewarm_opts,
                            bundle_js=bundle_js_pipe,
                            persistent_node=None,
                            no_web_cache=no_web_cache,
                        )
                    t_an_elapsed = time.perf_counter() - t_song

                    # Wait briefly if per-song AAC pre-encode is still finishing (~0ms in practice).
                    audio_m4a_str: str | None = None
                    if gpu_prewarm is not None:
                        aproc = getattr(gpu_prewarm, "audio_proc", None)
                        am4a = getattr(gpu_prewarm, "audio_m4a", None)
                        if aproc is not None and aproc.poll() is None:
                            try:
                                aproc.wait(timeout=1.0)
                            except subprocess.TimeoutExpired:
                                pass
                        if aproc is not None and aproc.poll() == 0 and am4a is not None and am4a.is_file():
                            audio_m4a_str = str(am4a)

                    while not worker_ready:
                        _drain_results(block=True)
                    _drain_results(block=False)

                    is_last = song_idx == (n_total - 1)
                    pkt_path = ipc_dir / f"pkt_{song_idx}.pkl"
                    with pkt_path.open("wb") as fh:
                        pickle.dump({
                            "song_idx": song_idx,
                            "job_dir": str(job_dir),
                            "output_mp4": str(_resolve_output_mp4(audio_path)),
                            "audio_m4a": audio_m4a_str,
                            "precomputed": precomputed,
                            "style": args.style,
                            "clip_start": clip_start,
                            "clip_duration": clip_duration,
                            "clip_highlight": clip_highlight,
                            "width": width,
                            "height": height,
                            "fps": fps,
                            "key": args.key,
                            "lyrics_path": str(args.lyrics) if args.lyrics is not None else None,
                            "bg_image": str(args.bg_image) if args.bg_image is not None else None,
                            "bg_vinyl": args.bg_vinyl,
                            "instruments_mode": instruments_mode,
                            "quality": args.quality,
                            "workers": tail_workers if is_last else pipe_workers,
                            "encoder": args.encoder,
                            "renderer": args.renderer,
                            "t_song": t_song,
                            "analysis_seconds": t_an_elapsed,
                        }, fh, protocol=pickle.HIGHEST_PROTOCOL)
                    inflight_cleanup[song_idx] = (gpu_prewarm, job_dir, no_web_cache)
                    req_q.put({"pkt_path": str(pkt_path)})

                req_q.put(None)
                while completed_count < n_total:
                    _drain_results(block=True)
            finally:
                try:
                    req_q.put_nowait(None)
                except Exception:
                    pass
                worker_proc.join(timeout=15.0)
                if worker_proc.is_alive():
                    worker_proc.terminate()
                    worker_proc.join(timeout=5.0)
                predec_pool.shutdown(wait=True)
                for s_k in list(inflight_cleanup.keys()):
                    _cleanup_song_resources(s_k)
                for bw in bg_writers_all:
                    bw.join()
                shutil.rmtree(ipc_dir, ignore_errors=True)
        else:
            for song_idx, audio_path in enumerate(audio_inputs):
                t_song = time.perf_counter()
                job_dir, precomputed, bg_writer, prewarm, gpu_prewarm = ensure_analyzed_job(
                    audio_path,
                    device=args.device,
                    use_fast_roformer=instruments_mode != "off",
                    separator=args.separator,
                    lyrics_path=args.lyrics,
                    prewarm_opts=prewarm_opts,
                    instruments_mode=instruments_mode,
                    combined=args.combined,
                    persistent_cache=persistent_cache,
                    no_web_cache=no_web_cache,
                )
                try:
                    if args.combined and bg_writer is not None:
                        bg_writer.join()
                        bg_writer = None

                    if instruments_mode == "on" and (precomputed is None or precomputed.get("multi_inst") is None):
                        print("[2/3] Ensuring 6-stem + YourMT3+ multi-instrument cache...", flush=True)
                        ensure_multi_instrument_analysis(job_dir, allow_compute=True, write_cache=not no_web_cache)

                    output_mp4 = _resolve_output_mp4(audio_path)
                    print(f"[3/3] Rendering Stage MV -> {output_mp4}", flush=True)
                    summary = render_stage_video(
                        job_dir=job_dir,
                        output_mp4=output_mp4,
                        mode="rhythmgame",
                        style=args.style,
                        start=clip_start,
                        duration=clip_duration,
                        auto_highlight=clip_highlight,
                        width=width,
                        height=height,
                        fps=fps,
                        key=args.key,
                        combined=args.combined,
                        lyrics_path=args.lyrics,
                        bg_image=args.bg_image,
                        bg_vinyl=args.bg_vinyl,
                        instruments_mode=instruments_mode,
                        quality=args.quality,
                        workers=args.workers,
                        encoder=args.encoder,
                        renderer=args.renderer,
                        precomputed=precomputed,
                        prewarm=prewarm,
                        gpu_prewarm=gpu_prewarm,
                    )
                finally:
                    if prewarm is not None:
                        prewarm.close()
                    if gpu_prewarm is not None:
                        try:
                            gpu_prewarm.close()  # type: ignore[attr-defined]
                        except Exception:
                            pass
                if bg_writer is not None:
                    bg_writer.join()
                if no_web_cache:
                    shutil.rmtree(job_dir, ignore_errors=True)
                summary["total_wall_seconds"] = round(time.perf_counter() - t_song, 2)
                all_summaries[song_idx] = summary
    finally:
        if persistent_cache is not None and persistent_cache.get("node_session") is not None:
            try:
                persistent_cache["node_session"].close()
            except Exception:
                pass

    final_items = [s for s in all_summaries if s is not None]
    if len(final_items) == 1:
        print(json.dumps(final_items[0], indent=2), flush=True)
    else:
        print(json.dumps({
            "batch_count": len(final_items),
            "pipelined": use_pipeline,
            "no_web_cache": no_web_cache,
            "batch_total_wall_seconds": round(time.perf_counter() - t_total, 2),
            "avg_seconds_per_song": round((time.perf_counter() - t_total) / max(1, len(final_items)), 2),
            "items": final_items,
        }, indent=2), flush=True)


if __name__ == "__main__":
    main()
