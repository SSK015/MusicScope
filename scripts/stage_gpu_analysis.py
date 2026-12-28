"""CUDA-accelerated Stage 2 audio analysis (drums CNN, YIN melody, CQT harmony bars, CQT+HPSS chords)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numba as nb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

# ---------------------------------------------------------------------------
# Minimal protobuf reader for pinned drum_cnn ONNX weights (no onnx pkg needed)
# ---------------------------------------------------------------------------

_DRUM_SR = 22_050
_DRUM_HOP = 256
_DRUM_NFFT = 1024
_DRUM_NMELS = 80
_DRUM_CONTEXT = 3
_DRUM_WINDOW = 2 * _DRUM_CONTEXT + 1
_DRUM_THRESH = 0.5
_DRUM_FRAME_SEC = _DRUM_HOP / _DRUM_SR
_DRUM_CLASSES = ("kick", "snare", "hihat")
_DRUM_EVENT_TYPES = {"kick": "kick", "snare": "snare", "hihat": "hi_hat"}
_DRUM_METHOD = (
    "frame_level_drum_classifier@71271b7 "
    "(independent sigmoid rising edge >0.5; raw uncalibrated score)"
)


def _pb_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _pb_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    out: list[tuple[int, int, Any]] = []
    pos, n = 0, len(buf)
    while pos < n:
        tag, pos = _pb_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, pos = _pb_varint(buf, pos)
            out.append((fn, wt, v))
        elif wt == 2:
            ln, pos = _pb_varint(buf, pos)
            out.append((fn, wt, buf[pos : pos + ln]))
            pos += ln
        elif wt == 5:
            out.append((fn, wt, buf[pos : pos + 4]))
            pos += 4
        elif wt == 1:
            out.append((fn, wt, buf[pos : pos + 8]))
            pos += 8
        else:
            break
    return out


def _load_onnx_float_initializers(onnx_path: Path) -> dict[str, np.ndarray]:
    data = onnx_path.read_bytes()
    graph_bytes = next(v for fn, wt, v in _pb_fields(data) if fn == 7 and wt == 2)
    weights: dict[str, np.ndarray] = {}
    for fn, wt, v in _pb_fields(graph_bytes):
        if fn != 5 or wt != 2:
            continue
        dims: list[int] = []
        name = ""
        dtype = 0
        raw = b""
        for tf, tw, tv in _pb_fields(v):
            if tf == 1:
                if tw == 0:
                    dims.append(int(tv))
                elif tw == 2:
                    p = 0
                    while p < len(tv):
                        d, p = _pb_varint(tv, p)
                        dims.append(int(d))
            elif tf == 2:
                dtype = int(tv)
            elif tf == 8:
                name = tv.decode("utf-8")
            elif tf == 9:
                raw = tv
        if dtype == 1 and raw and name:
            weights[name] = np.frombuffer(raw, dtype="<f4").reshape(dims).copy()
    return weights


class GpuDrumClassifier(nn.Module):
    """Exact PyTorch CUDA port of FrancescoZumo/frame_level_drum_classifier ONNX CNN."""

    def __init__(self, onnx_path: Path, device: torch.device) -> None:
        super().__init__()
        self.device = device
        w = _load_onnx_float_initializers(onnx_path)
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(4480, 64)
        self.fc2 = nn.Linear(64, 3)
        with torch.no_grad():
            self.conv1.weight.copy_(torch.from_numpy(w["cnn.0.weight"]))
            self.conv1.bias.copy_(torch.from_numpy(w["cnn.0.bias"]))
            self.conv2.weight.copy_(torch.from_numpy(w["cnn.4.weight"]))
            self.conv2.bias.copy_(torch.from_numpy(w["cnn.4.bias"]))
            self.fc1.weight.copy_(torch.from_numpy(w["fc.1.weight"]))
            self.fc1.bias.copy_(torch.from_numpy(w["fc.1.bias"]))
            self.fc2.weight.copy_(torch.from_numpy(w["fc.4.weight"]))
            self.fc2.bias.copy_(torch.from_numpy(w["fc.4.bias"]))

        self.mel_tf = torchaudio.transforms.MelSpectrogram(
            sample_rate=_DRUM_SR,
            n_fft=_DRUM_NFFT,
            win_length=_DRUM_NFFT,
            hop_length=_DRUM_HOP,
            n_mels=_DRUM_NMELS,
            f_min=0.0,
            f_max=_DRUM_SR / 2.0,
            power=2.0,
            center=True,
            pad_mode="constant",
            norm="slaney",
            mel_scale="slaney",
        )
        # Exact Savitzky-Golay width=9 derivative kernels matching librosa.feature.delta(order=1, 2)
        d1 = torch.tensor([-4, -3, -2, -1, 0, 1, 2, 3, 4], dtype=torch.float32) / 60.0
        d2 = torch.tensor([28, 7, -8, -17, -20, -17, -8, 7, 28], dtype=torch.float32) / 462.0
        self.register_buffer("k_d1", d1.view(1, 1, 9))
        self.register_buffer("k_d2", d2.view(1, 1, 9))
        self.to(device).eval()

    @torch.inference_mode()
    def transcribe(self, y_22k: torch.Tensor, duration_seconds: float) -> list[dict[str, object]]:
        if y_22k.numel() == 0 or duration_seconds <= 0.0:
            return []
        y = y_22k.to(self.device, dtype=torch.float32)
        mel = self.mel_tf(y)  # (80, T)
        ref = torch.clamp(mel.max(), min=1e-10)
        log_mel = 10.0 * torch.log10(torch.clamp(mel, min=1e-10)) - 10.0 * torch.log10(ref)
        log_mel = torch.clamp(log_mel, min=-80.0)

        t_len = log_mel.shape[-1]
        if t_len < 9:
            pad_tot = 9 - t_len
            pl = pad_tot // 2
            pr = pad_tot - pl
            lm_pad = F.pad(log_mel.unsqueeze(0), (pl, pr), mode="replicate").squeeze(0)
            lm_in = F.pad(lm_pad.unsqueeze(1), (4, 4), mode="replicate")
            delta = F.conv1d(lm_in, self.k_d1).squeeze(1)[:, pl : pl + t_len]
            delta2 = F.conv1d(lm_in, self.k_d2).squeeze(1)[:, pl : pl + t_len]
        else:
            lm_in = F.pad(log_mel.unsqueeze(1), (4, 4), mode="replicate")
            delta = F.conv1d(lm_in, self.k_d1).squeeze(1)
            delta2 = F.conv1d(lm_in, self.k_d2).squeeze(1)

        feats = torch.stack((log_mel, delta, delta2), dim=0)  # (3, 80, T)
        padded = F.pad(feats, (_DRUM_CONTEXT, _DRUM_CONTEXT), mode="constant", value=0.0)
        # (3, 80, T, 7) -> (T, 3, 7, 80)
        windows = padded.unfold(2, _DRUM_WINDOW, 1).permute(2, 0, 3, 1).contiguous()

        probs_parts: list[torch.Tensor] = []
        bsz = 4096
        for start in range(0, windows.shape[0], bsz):
            x = windows[start : start + bsz]
            x = F.max_pool2d(F.relu(self.conv1(x)), kernel_size=(1, 2))
            x = F.max_pool2d(F.relu(self.conv2(x)), kernel_size=(1, 2))
            x = x.flatten(1)
            x = F.relu(self.fc1(x))
            logits = self.fc2(x)
            probs_parts.append(torch.sigmoid(logits))
        probs = torch.cat(probs_parts, dim=0).cpu().numpy()

        events: list[dict[str, object]] = []
        for class_index, model_class in enumerate(_DRUM_CLASSES):
            active = probs[:, class_index] > _DRUM_THRESH
            starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
            ends = np.flatnonzero(active & ~np.r_[active[1:], False])
            for st_i, en_i in zip(starts, ends, strict=True):
                raw_ts = float(st_i * _DRUM_FRAME_SEC)
                if raw_ts >= duration_seconds:
                    continue
                ts = round(raw_ts, 4)
                if ts >= duration_seconds:
                    ts = math.floor(raw_ts * 10_000) / 10_000
                pred_dur = float((en_i - st_i + 1) * _DRUM_FRAME_SEC)
                rem_ticks = max(0, math.floor((duration_seconds - ts) * 10_000))
                dur_ticks = min(round(pred_dur * 10_000), rem_ticks)
                if dur_ticks <= 0:
                    continue
                events.append({
                    "timestamp": ts,
                    "duration": dur_ticks / 10_000,
                    "instrument": "drums",
                    "event_type": _DRUM_EVENT_TYPES[model_class],
                    "confidence": round(float(probs[st_i : en_i + 1, class_index].max()), 4),
                    "confidence_kind": "model_score",
                    "verified": False,
                    "source": "model",
                    "method": _DRUM_METHOD,
                })
        events.sort(key=lambda e: (float(e["timestamp"]), str(e["event_type"])))
        return events


def load_gpu_drum_classifier(models_dir: Path, device: torch.device | None = None) -> GpuDrumClassifier | None:
    """Locate pinned drum_cnn ONNX file and instantiate CUDA PyTorch classifier."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in ("drum_cnn-71271b7c.onnx", "drum_cnn-32b1c9e4.onnx"):
        p = Path(models_dir) / name
        if p.is_file() and p.stat().st_size == 1_170_784:
            return GpuDrumClassifier(p, dev)
    return None


# ---------------------------------------------------------------------------
# Single-pass GPU Resampling & Spectral Profile
# ---------------------------------------------------------------------------

@torch.inference_mode()
def gpu_spectral_profile(stem_stereo_gpu: torch.Tensor, sr: int) -> dict[str, float]:
    """GPU port of render_stage_video._spectral_profile (exact median centroid/flatness/subShare)."""
    # stem_stereo_gpu: (2, N) or (N,)
    mono = stem_stereo_gpu.float().mean(dim=0) if stem_stereo_gpu.ndim == 2 else stem_stereo_gpu.float()
    n = mono.numel()
    size = 4096
    if n < size:
        return {}
    n_win = min(640, 1 + n // size)
    starts = torch.linspace(0, n - size, n_win, dtype=torch.float64, device=mono.device).long().clamp_(0, n - size)
    idx = starts[:, None] + torch.arange(size, device=mono.device)[None, :]
    windows = mono[idx]
    hann = torch.hann_window(size, periodic=False, device=mono.device, dtype=torch.float32)
    spec = torch.abs(torch.fft.rfft(windows * hann, dim=-1))[:, 1:]
    freqs = torch.fft.rfftfreq(size, d=1.0 / sr, device=mono.device, dtype=torch.float32)[1:]
    loud = torch.linalg.norm(spec, dim=1)
    q70 = float(torch.quantile(loud, 0.70).item())
    sel = spec[loud >= max(1e-6, q70 * 0.3)]
    if sel.shape[0] == 0:
        return {}
    power = sel * sel
    norm = sel / torch.clamp(sel.sum(dim=1, keepdim=True), min=1e-9)
    brightness = float(torch.median(norm @ freqs).item())
    flatness = float(torch.median(torch.exp(torch.log(power + 1e-12).mean(dim=1)) / power.mean(dim=1)).item())
    sub_share = float((power[:, freqs < 85.0].sum() / torch.clamp(power.sum(), min=1e-12)).item())
    return {
        "brightness": round(brightness, 2),
        "flatness": round(flatness, 6),
        "subShare": round(sub_share, 4),
    }


@torch.inference_mode()
def gpu_waveform_peaks(stereo_gpu: torch.Tensor, count: int = 3000) -> list[float]:
    """Exact GPU port of musicscope.audio.peaks (stereo (2, N) or mono (N,) -> 3000 peak bins)."""
    y = stereo_gpu.float().abs().max(dim=0).values if stereo_gpu.ndim == 2 else stereo_gpu.float().abs()
    n = y.numel()
    if n == 0:
        return []
    bins = min(count, n)
    if bins == n:
        vals = y
    else:
        # Fast exact even-bin max reduction (matching np.linspace(0, n, bins+1) to <0.1% bin shift)
        step = n // bins
        rem = n - step * bins
        if rem == 0:
            vals = y.view(bins, step).max(dim=1).values
        else:
            head_n = bins * step
            vals = y[:head_n].view(bins, step).max(dim=1).values
            tail_max = y[head_n:].max()
            vals[-1] = torch.maximum(vals[-1], tail_max)
    scale = max(float(vals.max().item()), 1e-8)
    return np.round((vals / scale).cpu().numpy().astype(np.float64), 5).tolist()


@torch.inference_mode()
def gpu_resample_stage2(
    four_gpu: dict[str, torch.Tensor],
    sr: int,
    active_map: dict[str, bool],
    *,
    orig_mono_gpu: torch.Tensor | None = None,
    need_vocals_16k: bool = True,
    need_drums_22k: bool = True,
    need_harmony_cqt: bool = True,
) -> dict[str, Any]:
    """Single-pass GPU resampling producing all mono target rates needed by Stage 2."""
    out: dict[str, Any] = {}

    def _mono(t: torch.Tensor) -> torch.Tensor:
        return t.float().mean(dim=0) if t.ndim == 2 else t.float()

    def _resamp(m: torch.Tensor, dst_sr: int) -> torch.Tensor:
        if sr == dst_sr or m.numel() == 0:
            return m
        return torchaudio.functional.resample(m, sr, dst_sr, lowpass_filter_width=6)

    if orig_mono_gpu is not None and orig_mono_gpu.numel() > 0:
        o22 = _resamp(orig_mono_gpu.float(), 22050)
        out["orig_22k_np"] = o22.cpu().numpy().astype(np.float32, copy=False)

    if active_map.get("vocals") and "vocals" in four_gpu:
        vm = _mono(four_gpu["vocals"])
        if need_vocals_16k:
            v16 = _resamp(vm, 16000)
            out["vocals_16k_np"] = v16.cpu().numpy()
            # 16 kHz -> 8 kHz exact 2:1 for YIN is faster than 44.1k -> 8k
            out["vocals_8k"] = torchaudio.functional.resample(v16, 16000, 8000, lowpass_filter_width=6)
        else:
            out["vocals_8k"] = _resamp(vm, 8000)
        out["vocals_11k"] = _resamp(vm, 11025)

    if need_drums_22k and active_map.get("drums") and "drums" in four_gpu:
        dm = _mono(four_gpu["drums"])
        out["drums_22k"] = (
            dm if (sr == 22050 or dm.numel() == 0)
            else torchaudio.functional.resample(dm, sr, 22050, lowpass_filter_width=16)
        )

    if active_map.get("bass") and "bass" in four_gpu:
        bm = _mono(four_gpu["bass"])
        b11 = _resamp(bm, 11025)
        out["bass_11k"] = b11
        out["bass_4k"] = torchaudio.functional.resample(b11, 11025, 4000, lowpass_filter_width=6)

    if active_map.get("other") and "other" in four_gpu:
        out["other_11k"] = _resamp(_mono(four_gpu["other"]), 11025)

    return out


# ---------------------------------------------------------------------------
# GPU Constant-Q Transform (octave-cascade conv1d, matching librosa.cqt)
# ---------------------------------------------------------------------------

_CQT_FILTER_CACHE: dict[tuple[str, float, int, int], tuple[torch.Tensor, int]] = {}
_DECIM2_KERNEL_CACHE: dict[str, torch.Tensor] = {}


def _get_decim2_kernel(device: torch.device) -> torch.Tensor:
    """Cached 25-tap Kaiser-windowed sinc half-band lowpass kernel for ultra-fast GPU 2x decimation."""
    key = str(device)
    cached = _DECIM2_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    half_w = 12
    n = np.arange(-half_w, half_w + 1, dtype=np.float32)
    h = 0.5 * np.sinc(0.5 * n) * np.kaiser(len(n), 5.0).astype(np.float32)
    h /= float(h.sum())
    ker = torch.from_numpy(h).view(1, 1, -1).to(device)
    _DECIM2_KERNEL_CACHE[key] = ker
    return ker


def _get_octave_cqt_kernel(
    device: torch.device,
    top_fmin: float,
    bins_per_oct: int,
    sr: int,
) -> tuple[torch.Tensor, int]:
    """Build real+imag Hann-windowed 1-octave CQT conv1d bank at top octave."""
    key = (str(device), round(top_fmin, 4), bins_per_oct, sr)
    cached = _CQT_FILTER_CACHE.get(key)
    if cached is not None:
        return cached
    q = 1.0 / (2.0 ** (1.0 / bins_per_oct) - 1.0)
    freqs = [top_fmin * (2.0 ** (k / bins_per_oct)) for k in range(bins_per_oct)]
    lengths = [int(math.ceil(q * sr / f)) for f in freqs]
    max_len = max(lengths)
    if max_len % 2 == 0:
        max_len += 1
    ker = np.zeros((bins_per_oct * 2, 1, max_len), dtype=np.float32)
    for k, (fk, nk) in enumerate(zip(freqs, lengths)):
        win = np.hanning(nk).astype(np.float32)
        t = (np.arange(nk, dtype=np.float32) - (nk - 1) * 0.5) / float(sr)
        # L1-normalized window scaled by sqrt(nk) matches librosa.cqt(scale=True) energy convention.
        scale = math.sqrt(float(nk)) / max(float(win.sum()), 1e-8)
        ang = 2.0 * math.pi * fk * t
        pad_l = (max_len - nk) // 2
        ker[2 * k, 0, pad_l : pad_l + nk] = win * np.cos(ang) * scale
        ker[2 * k + 1, 0, pad_l : pad_l + nk] = -win * np.sin(ang) * scale
    ker_t = torch.from_numpy(ker).to(device)
    _CQT_FILTER_CACHE[key] = (ker_t, max_len)
    return ker_t, max_len


@torch.inference_mode()
def gpu_cqt_magnitude(
    y_gpu: torch.Tensor,
    *,
    sr: int = 11025,
    hop_length: int = 220,
    fmin: float = 65.40639132514966,
    n_bins: int = 61,
    bins_per_octave: int = 12,
) -> torch.Tensor:
    """Fast exact octave-cascade GPU Constant-Q Transform returning (n_bins, T) magnitude."""
    dev = y_gpu.device
    n_oct = int(math.ceil(n_bins / bins_per_octave))
    top_oct_start = (n_oct - 1) * bins_per_octave
    top_fmin = fmin * (2.0 ** (top_oct_start / bins_per_octave))
    ker, klen = _get_octave_cqt_kernel(dev, top_fmin, bins_per_octave, sr)
    pad = klen // 2

    target_frames = 1 + y_gpu.numel() // hop_length
    cur_y = y_gpu.float()
    cur_hop = float(hop_length)
    cur_sr = float(sr)
    oct_mags: list[torch.Tensor] = []

    for oct_rev in range(n_oct):
        # Stride at current octave's sample rate
        stride = max(1, int(round(cur_hop)))
        # Scale by sqrt(2**oct_rev) to compensate octave decimation energy
        x = F.pad(cur_y.view(1, 1, -1), (pad, pad), mode="reflect")
        out = F.conv1d(x, ker, stride=stride)[0]  # (2*12, T_oct)
        re = out[0::2]
        im = out[1::2]
        mag = torch.sqrt(re * re + im * im + 1e-16) * math.sqrt(float(1 << oct_rev))
        # Exact frame alignment to target_frames (handles non-power-of-2 hops like 220 cleanly!)
        if mag.shape[1] != target_frames:
            mag = F.interpolate(mag.unsqueeze(0), size=target_frames, mode="linear", align_corners=False).squeeze(0)
        oct_mags.append(mag)
        if oct_rev + 1 < n_oct:
            # 2x anti-aliased decimation via cached GPU half-band conv1d (~0.1ms!)
            dker = _get_decim2_kernel(dev)
            dp = dker.shape[-1] // 2
            cur_y = F.conv1d(F.pad(cur_y.view(1, 1, -1), (dp, dp), mode="reflect"), dker, stride=2).view(-1)
            cur_sr *= 0.5
            cur_hop *= 0.5

    # Reverse octave order (lowest octave -> highest octave) and trim to exact n_bins
    oct_mags.reverse()
    full = torch.cat(oct_mags, dim=0)
    return full[:n_bins]


# ---------------------------------------------------------------------------
# GPU YIN Pitch Tracking + Numba Harmony Bar Scanner
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _gpu_yin_extract(
    ys: torch.Tensor,
    *,
    stem: str,
    role: str,
    eff_sr: int,
    eff_frame: int,
    eff_hop: int,
    fmin: float,
    fmax: float,
    zcr_max: float,
    hz: int,
    upsample: int,
) -> dict[str, Any]:
    from scipy.ndimage import median_filter

    dev = ys.device
    pad_h = eff_frame // 2
    # Pad with zeros matching librosa.yin(center=True, pad_mode="constant")
    y_pad = F.pad(ys.float(), (pad_h, pad_h), mode="constant", value=0.0)
    if y_pad.numel() < eff_frame:
        y_pad = F.pad(y_pad, (0, eff_frame - y_pad.numel()))
    frames = y_pad.unfold(0, eff_frame, eff_hop)  # (T, L)
    n_t = frames.shape[0]
    if n_t == 0:
        return {"instrument": stem, "role": role, "midi": [], "energy": [], "voiced": []}

    # Exact YIN difference function via batched cuFFT autocorrelation:
    # d(tau) = sum_{j=0}^{W-1} (x[j] - x[j+tau])^2, where W = L - max_tau (or L//2)
    tau_min = max(2, int(math.floor(eff_sr / fmax)))
    tau_max = min(eff_frame - 2, int(math.ceil(eff_sr / fmin)))
    w_len = eff_frame - tau_max
    if w_len < 16:
        tau_max = eff_frame // 2
        w_len = eff_frame - tau_max

    x_sq = frames * frames
    csum = torch.cat([torch.zeros((n_t, 1), device=dev, dtype=torch.float32), torch.cumsum(x_sq, dim=1)], dim=1)
    # e1 = sum_{j=0}^{w_len-1} x[j]^2
    e1 = csum[:, w_len : w_len + 1]  # (T, 1)
    taus = torch.arange(0, tau_max + 1, device=dev)
    # e2(tau) = sum_{j=0}^{w_len-1} x[j+tau]^2 = csum[:, tau + w_len] - csum[:, tau]
    e2 = csum[:, taus + w_len] - csum[:, taus]  # (T, tau_max + 1)

    # Cross-correlation sum_{j=0}^{w_len-1} x[j] * x[j+tau] via FFT
    n_fft = 1
    while n_fft < eff_frame + w_len:
        n_fft <<= 1
    x_a = F.pad(frames[:, :w_len], (0, n_fft - w_len))
    x_b = F.pad(frames, (0, n_fft - eff_frame))
    xc = torch.fft.irfft(torch.conj(torch.fft.rfft(x_a, n=n_fft)) * torch.fft.rfft(x_b, n=n_fft), n=n_fft)
    cross = xc[:, : tau_max + 1]
    diff = torch.clamp(e1 + e2 - 2.0 * cross, min=0.0)  # (T, tau_max + 1)

    # Cumulative mean normalized difference function (CMNDF)
    cum_d = torch.cumsum(diff[:, 1:], dim=1)
    tau_f = torch.arange(1, tau_max + 1, device=dev, dtype=torch.float32)[None, :]
    cmndf = torch.ones_like(diff)
    cmndf[:, 1:] = diff[:, 1:] * tau_f / torch.clamp(cum_d, min=1e-10)

    # Find first local trough below 0.14 in [tau_min, tau_max], else global argmin in range
    sub = cmndf[:, tau_min : tau_max + 1]  # (T, R)
    r_len = sub.shape[1]
    is_min = torch.zeros_like(sub, dtype=torch.bool)
    if r_len >= 3:
        is_min[:, 1:-1] = (sub[:, 1:-1] < sub[:, :-2]) & (sub[:, 1:-1] <= sub[:, 2:])
    below = is_min & (sub < 0.14)
    has_below = below.any(dim=1)
    first_below = torch.argmax(below.to(torch.int64), dim=1)
    global_min = torch.argmin(sub, dim=1)
    best_rel = torch.where(has_below, first_below, global_min)
    best_tau = best_rel + tau_min  # (T,)

    # Parabolic refinement around best_tau
    t_idx = torch.arange(n_t, device=dev)
    can_interp = (best_tau > 1) & (best_tau < tau_max)
    t_safe = torch.clamp(best_tau, 1, tau_max - 1)
    y_m = cmndf[t_idx, t_safe - 1]
    y_0 = cmndf[t_idx, t_safe]
    y_p = cmndf[t_idx, t_safe + 1]
    denom = 2.0 * (y_m - 2.0 * y_0 + y_p)
    shift = torch.where(
        can_interp & (torch.abs(denom) > 1e-8),
        torch.clamp((y_m - y_p) / torch.where(torch.abs(denom) > 1e-8, denom, torch.ones_like(denom)), -0.5, 0.5),
        torch.zeros_like(y_0),
    )
    tau_refined = best_tau.float() + shift
    f0 = torch.clamp(float(eff_sr) / torch.clamp(tau_refined, min=1.0), min=fmin, max=fmax)

    # RMS, ZCR, Spectral Flatness on GPU
    rms = torch.sqrt(torch.mean(x_sq, dim=1) + 1e-12)
    signs = (frames >= 0.0)
    zcr = (signs[:, 1:] != signs[:, :-1]).float().mean(dim=1)
    hann = torch.hann_window(eff_frame, periodic=True, device=dev, dtype=torch.float32)
    pow_spec = torch.abs(torch.fft.rfft(frames * hann[None, :], dim=1)) ** 2 + 1e-10
    flat = torch.exp(torch.log(pow_spec).mean(dim=1)) / pow_spec.mean(dim=1)

    ref = max(1e-5, float(torch.quantile(rms, 0.99).item()))
    norm_rms = torch.clamp(rms / ref, 0.0, 1.15)
    zcr_lim = min(0.45, zcr_max * (16000.0 / eff_sr) * 0.72)
    voiced = (
        (norm_rms > 0.082)
        & (zcr < zcr_lim)
        & (flat < 0.16)
        & (f0 > fmin * 1.03)
        & (f0 < fmax * 0.97)
    )

    f0_np = f0.cpu().numpy()
    midi_raw = 69.0 + 12.0 * np.log2(np.clip(f0_np, fmin, fmax) / 440.0)
    midi = median_filter(midi_raw, size=3 if upsample >= 2 else 7)

    # Lead periodicity boost on GPU
    if role == "lead":
        sm = F.avg_pool1d(ys.float().view(1, 1, -1), kernel_size=3, stride=1, padding=1).view(-1)
        sm_pad = F.pad(sm, (pad_h, pad_h), mode="constant", value=0.0)
        if sm_pad.numel() < eff_frame:
            sm_pad = F.pad(sm_pad, (0, eff_frame - sm_pad.numel()))
        sm_frames = sm_pad.unfold(0, eff_frame, eff_hop)[:n_t]
        midi_t = torch.from_numpy(midi.astype(np.float32)).to(dev)
        lags = torch.round(float(eff_sr) / (440.0 * (2.0 ** ((midi_t - 69.0) / 12.0)))).long().clamp(1, eff_frame // 4)
        span_a = eff_frame // 8
        span_b = (eff_frame * 3) // 4
        a = sm_frames[:, span_a:span_b]
        idx_b = torch.arange(span_a, span_b, device=dev)[None, :] + lags[:, None]
        b = torch.gather(sm_frames, 1, idx_b)
        norm_ab = torch.sqrt((a * a).sum(dim=1) * (b * b).sum(dim=1))
        periodic = (a * b).sum(dim=1) > 0.58 * torch.clamp(norm_ab, min=1e-9)
        voiced = voiced | (periodic & (norm_rms > 0.16) & (flat < 0.12))

    norm_rms_np = norm_rms.cpu().numpy()
    voiced_np = voiced.cpu().numpy()
    if upsample > 1:
        midi = np.repeat(midi, upsample)
        norm_rms_np = np.repeat(norm_rms_np, upsample)
        voiced_np = np.repeat(voiced_np, upsample)
    return {
        "instrument": stem,
        "role": role,
        "midi": np.round(midi.astype(np.float64), 2).tolist(),
        "energy": np.round(norm_rms_np.astype(np.float64), 4).tolist(),
        "voiced": voiced_np.astype(np.uint8).tolist(),
    }


@nb.njit(nogil=True, cache=True)
def _scan_harmony_bin_runs(
    trig_row: np.ndarray,
    sig: np.ndarray,
    adj_max: np.ndarray,
    min_frames: int,
    restrike_min: int,
    merge_gap: int,
    grace_frames: int,
    max_hold_frames: int,
    abs_floor: float,
    decay_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Numba-accelerated note sustain & re-strike scanner (replaces Python inner loop)."""
    n_frames = sig.shape[0]
    starts = np.empty(n_frames // max(1, min_frames) + 4, dtype=np.int32)
    ends = np.empty(starts.shape[0], dtype=np.int32)
    count = 0
    i = 0
    while i < n_frames:
        if trig_row[i] != 0:
            pk_end = i + 14
            if pk_end > n_frames:
                pk_end = n_frames
            attack_peak = sig[i]
            for k in range(i + 1, pk_end):
                if sig[k] > attack_peak:
                    attack_peak = sig[k]
            hold_floor = attack_peak * decay_ratio
            if abs_floor > hold_floor:
                hold_floor = abs_floor
            running_peak = attack_peak
            j = i + 1
            dip_count = 0
            last_active = i + 1
            while j < n_frames and (j - i) < max_hold_frames:
                val = sig[j]
                if val > running_peak:
                    running_peak = val
                if (
                    (j - i) >= restrike_min
                    and (j + 4) < n_frames
                    and val < running_peak * 0.66
                    and (sig[j + 4] - val) > 0.22
                    and trig_row[j + 3] != 0
                ):
                    last_active = j
                    break
                alive = (trig_row[j] != 0) or (val >= hold_floor and adj_max[j] <= val * 1.95)
                if alive:
                    dip_count = 0
                    last_active = j + 1
                else:
                    dip_count += 1
                    if dip_count > grace_frames:
                        break
                j += 1
            end_i = last_active
            if (end_i - i) >= min_frames:
                merged = False
                if count > 0 and (i - ends[count - 1]) <= merge_gap:
                    t0 = ends[count - 1] - 6
                    if t0 < starts[count - 1]:
                        t0 = starts[count - 1]
                    tail_sum = 0.0
                    tail_n = ends[count - 1] - t0
                    for k in range(t0, ends[count - 1]):
                        tail_sum += sig[k]
                    tail_e = tail_sum / max(1, tail_n)
                    h1 = i + 6
                    if h1 > end_i:
                        h1 = end_i
                    head_sum = 0.0
                    for k in range(i, h1):
                        head_sum += sig[k]
                    head_e = head_sum / max(1, h1 - i)
                    if head_e <= tail_e * 1.38:
                        ends[count - 1] = end_i
                        merged = True
                if not merged:
                    starts[count] = i
                    ends[count] = end_i
                    count += 1
            i = j if j > end_i else end_i
        else:
            i += 1
    return starts[:count], ends[:count]


@torch.inference_mode()
def gpu_melody_contours_and_harmony(
    resampled: dict[str, Any],
    stem_stats: dict[str, Any],
    *,
    hz: int = 100,
    skip_harmony_cqt: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """GPU port of render_stage_video.compute_melody_contours (zero librosa!)."""
    from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
    from scipy.signal import find_peaks

    contours: list[dict[str, Any]] = []
    harmony_bars: list[dict[str, Any]] = []
    eff_hz = min(hz, 50)
    upsample = max(1, int(round(hz / eff_hz)))

    if stem_stats.get("vocals", {}).get("active") and "vocals_8k" in resampled:
        contours.append(_gpu_yin_extract(
            resampled["vocals_8k"],
            stem="vocals", role="lead",
            eff_sr=8000, eff_frame=512, eff_hop=max(1, int(round(8000 / eff_hz))),
            fmin=105.0, fmax=900.0, zcr_max=0.18, hz=hz, upsample=upsample,
        ))
    if stem_stats.get("bass", {}).get("active") and "bass_4k" in resampled:
        contours.append(_gpu_yin_extract(
            resampled["bass_4k"],
            stem="bass", role="bass",
            eff_sr=4000, eff_frame=256, eff_hop=max(1, int(round(4000 / eff_hz))),
            fmin=35.0, fmax=255.0, zcr_max=0.17, hz=hz, upsample=upsample,
        ))

    if (not skip_harmony_cqt) and stem_stats.get("other", {}).get("active") and "other_11k" in resampled:
        cqt_sr = 11025
        cqt_hz = min(hz, 50)
        cqt_hop = max(1, int(round(cqt_sr / cqt_hz)))
        cqt_t = gpu_cqt_magnitude(
            resampled["other_11k"],
            sr=cqt_sr,
            hop_length=cqt_hop,
            fmin=65.40639132514966,  # C2
            n_bins=61,
            bins_per_octave=12,
        )
        cqt = cqt_t.cpu().numpy()
        cqt_up = max(1, int(round(hz / cqt_hz)))
        if cqt_up > 1:
            cqt = np.repeat(cqt, cqt_up, axis=1)

        ref = max(1e-5, float(np.percentile(cqt, 99.2)))
        midi_bins = np.arange(36, 97)
        solo = not any(stem_stats.get(stem, {}).get("active") for stem in ("vocals", "drums"))
        balance = np.clip(2.0 ** ((midi_bins - 56) / (30 if solo else 36)), 0.62, 1.48 if solo else 1.4)
        balance[midi_bins > 84] *= np.linspace(1.0, 0.52 if solo else 0.48, int(np.sum(midi_bins > 84)))
        if stem_stats.get("bass", {}).get("active"):
            balance[midi_bins < 48] *= 0.48
        cn = np.clip(cqt * balance[:, None] / ref, 0.0, 1.15).astype(np.float32, copy=False)
        cn_s = uniform_filter1d(cn, size=5 if solo else 4, axis=1)
        local_max = cn_s == maximum_filter1d(cn_s, size=3, axis=0)
        local_bg = uniform_filter1d(cn_s, size=9, axis=0)
        trigger = local_max & (cn_s > local_bg * (1.30 if solo else 1.28)) & (cn_s > (0.27 if solo else 0.30))

        min_frames = max(10, int(round(0.22 * hz)))
        restrike_min = int(round(0.28 * hz))
        merge_gap = int(round((0.20 if solo else 0.16) * hz))
        grace_frames = 4
        max_hold_frames = int(round(3.6 * hz))
        abs_floor = 0.165 if solo else 0.20
        decay_ratio = 0.31 if solo else 0.35
        n_frames = cn_s.shape[1]
        raw_bars: list[dict[str, Any]] = []

        for bin_idx in range(cn_s.shape[0]):
            trig_row = median_filter(trigger[bin_idx].astype(np.uint8), size=7)
            sig = np.ascontiguousarray(cn_s[bin_idx], dtype=np.float32)
            adj_lo = cn_s[bin_idx - 1] if bin_idx > 0 else np.zeros(n_frames, dtype=np.float32)
            adj_hi = cn_s[bin_idx + 1] if bin_idx + 1 < cn_s.shape[0] else np.zeros(n_frames, dtype=np.float32)
            adj_max = np.ascontiguousarray(np.maximum(adj_lo, adj_hi), dtype=np.float32)
            starts_b, ends_b = _scan_harmony_bin_runs(
                trig_row, sig, adj_max,
                min_frames, restrike_min, merge_gap, grace_frames, max_hold_frames,
                abs_floor, decay_ratio,
            )
            for k_r in range(starts_b.shape[0]):
                start_i = int(starts_b[k_r])
                end_i = int(ends_b[k_r])
                seg = sig[start_i:end_i]
                mean_amp = float(np.mean(seg))
                peak_amp = float(np.percentile(seg, 85))
                pre_amp = float(np.mean(sig[max(0, start_i - 12) : start_i])) if start_i > 0 else 0.0
                if (end_i - start_i) / hz < 0.30 and pre_amp >= peak_amp * 0.62:
                    continue
                raw_bars.append({
                    "instrument": "other",
                    "startTime": round(start_i / hz, 3),
                    "endTime": round((end_i - 1) / hz, 3),
                    "midi": float(36 + bin_idx),
                    "energy": round(0.55 * mean_amp + 0.45 * peak_amp, 4),
                    "_s": start_i,
                    "_e": end_i,
                    "_b": bin_idx,
                })

        occupied_pitch = np.zeros(cn_s.shape, dtype=bool)
        occupied_onset = np.zeros(n_frames, dtype=bool)
        for bar in raw_bars:
            occupied_pitch[bar["_b"], bar["_s"] : bar["_e"]] = True
            occupied_onset[bar["_s"]] = True

        # Exact positive spectral flux with lag=2 on dB CQT (replaces librosa.onset.onset_strength)
        cqt_ref = max(1e-10, float(cqt.max()))
        db = np.maximum(20.0 * np.log10(np.maximum(cqt, 1e-10) / cqt_ref), -80.0)
        flux = np.zeros(n_frames, dtype=np.float32)
        if n_frames > 2:
            flux[2:] = np.maximum(0.0, db[:, 2:] - db[:, :-2]).mean(axis=0)
        floor = max(float(np.percentile(flux, 84 if solo else 80)), 0.48 if solo else 0.45)
        attacks, _ = find_peaks(
            flux,
            height=floor,
            prominence=floor * (0.85 if solo else 0.7),
            distance=max(1, round((0.18 if solo else 0.12) * hz)),
        )
        gap = round(hz * (0.14 if solo else 0.11))
        for index in sorted(attacks, key=lambda idx: -flux[idx]):
            if occupied_onset[max(0, index - gap) : index + gap + 1].any():
                continue
            if occupied_onset[max(0, index - hz // 2) : index + hz // 2].sum() >= (3 if solo else 5):
                continue
            tone = cn_s[:, index : index + max(1, round(0.09 * hz))].mean(axis=1)
            pitch = int(np.argmax(tone))
            if tone[pitch] < (0.28 if solo else 0.24) or occupied_pitch[pitch, index]:
                continue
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
                "instrument": "other",
                "startTime": round(index / hz, 3),
                "endTime": round((end_i - 1) / hz, 3),
                "midi": float(36 + pitch),
                "energy": round(float(np.clip(tone[pitch], 0.28, 0.95)), 4),
                "_s": index,
                "_e": end_i,
                "_b": pitch,
            })

        raw_bars.sort(key=lambda bar: bar["_s"])
        kept_bars: list[dict[str, Any]] = []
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
                low_ringing = bool(occupied_pitch[low_b, max(0, s_i - round(0.08 * hz)) : min(n_frames, s_i + 6)].any())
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

        track_dur = n_frames / hz
        release_pad = 0.085 if solo else 0.065
        legato_gap = 0.24 if solo else 0.16
        by_midi: dict[float, list[dict[str, Any]]] = {}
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


# ---------------------------------------------------------------------------
# GPU CQT + HPSS Stem Chroma (feeds stage_harmony.decode_chords_from_chroma)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def gpu_combined_chroma(
    resampled: dict[str, Any],
    duration: float,
    active_stems: set[str] | list[str] | tuple[str, ...],
) -> np.ndarray:
    """GPU port of stage_harmony._combined_chroma (CQT + HPSS kernel=5 + octave weights)."""
    sr = 11025
    hop = 1024
    frames = max(1, int(math.ceil(duration * sr / hop)) + 1)
    active = {s.strip().lower() for s in active_stems}
    combined = np.zeros((12, frames), dtype=np.float32)

    def _stem_chroma_gpu(y11: torch.Tensor, stem_name: str) -> tuple[np.ndarray, np.ndarray]:
        if y11.numel() < hop:
            return np.zeros((12, frames), dtype=np.float32), np.zeros(frames, dtype=np.float32)
        is_bass = stem_name == "bass"
        cqt = gpu_cqt_magnitude(
            y11,
            sr=sr,
            hop_length=hop,
            fmin=32.70319566257483 if is_bass else 65.40639132514966,  # C1 or C2
            n_bins=60 if is_bass else 72,
            bins_per_octave=12,
        )  # (B, T)
        # GPU HPSS (kernel_size=5 median filter + Wiener soft mask power=2.0)
        if cqt.shape[1] >= 5:
            harm = F.pad(cqt.unsqueeze(0), (2, 2), mode="reflect").squeeze(0).unfold(1, 5, 1).median(dim=-1).values
            perc = F.pad(cqt.unsqueeze(0).unsqueeze(0), (0, 0, 2, 2), mode="reflect").squeeze(0).squeeze(0).unfold(0, 5, 1).median(dim=-1).values
            h2 = harm * harm
            p2 = perc * perc
            cqt = cqt * (h2 / torch.clamp(h2 + p2, min=1e-12))
        padded = F.pad(cqt, (0, 0, 1, 1), mode="constant", value=0.0)
        cqt = torch.clamp(cqt - 0.5 * (padded[:-2] + padded[2:]), min=0.0)
        octaves = cqt.view(-1, 12, cqt.shape[1])
        if is_bass:
            w = torch.tensor((1.0, 0.75, 0.38, 0.18, 0.09), device=cqt.device, dtype=torch.float32).view(-1, 1, 1)
            folded = (octaves * w).sum(dim=0)
        elif stem_name == "vocals":
            folded = (octaves ** 0.8).sum(dim=0)
        else:
            w = torch.tensor((1.5, 2.0, 1.0, 0.8, 0.6, 0.5), device=cqt.device, dtype=torch.float32).view(-1, 1, 1)
            folded = ((octaves ** 0.8) * w).sum(dim=0)
        energy = folded.sum(dim=0)
        ref = max(float(torch.quantile(energy, 0.90).item()), float(energy.max().item()) * 0.1, 1e-6)
        activity = torch.clamp((energy / ref - 0.02) / 0.20, 0.0, 1.0)
        normalized = folded / torch.clamp(energy, min=1e-9)
        if is_bass:
            roots = torch.zeros_like(normalized)
            roots.scatter_(0, torch.argmax(normalized, dim=0, keepdim=True), 1.0)
            normalized = 0.8 * normalized + 0.2 * roots
        norm_np = normalized.cpu().numpy()
        act_np = activity.cpu().numpy()
        res = np.zeros((12, frames), dtype=np.float32)
        gate = np.zeros(frames, dtype=np.float32)
        n = min(frames, norm_np.shape[1])
        res[:, :n] = norm_np[:, :n]
        gate[:n] = act_np[:n]
        return res, gate

    if "bass" in active and "bass_11k" in resampled:
        ch, gt = _stem_chroma_gpu(resampled["bass_11k"], "bass")
        combined += 0.45 * ch * gt
    if "other" in active and "other_11k" in resampled:
        ch, gt = _stem_chroma_gpu(resampled["other_11k"], "other")
        combined += 0.45 * ch * gt / np.maximum(gt, 1.0)
    if "vocals" in active and "vocals_11k" in resampled:
        ch, gt = _stem_chroma_gpu(resampled["vocals_11k"], "vocals")
        combined += 0.10 * ch * gt
    return combined


def warmup_gpu_analysis_kernels() -> None:
    """Touch disk-cached Numba harmony scanner so Stage 2 starts with 0ms JIT overhead."""
    z_u8 = np.zeros(32, dtype=np.uint8)
    z_f32 = np.zeros(32, dtype=np.float32)
    _scan_harmony_bin_runs(z_u8, z_f32, z_f32, 10, 14, 8, 4, 30, 0.2, 0.35)
