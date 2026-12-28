"""Multi-instrument separation (htdemucs_6s / BS-RoFormer-SW 6-stem) and transcription (YourMT3+)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import io
import json
import math
import os
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
ROFORMER_STEMS = ("bass", "drums", "other", "vocals", "guitar", "piano")
VALID_SEPARATORS = ("auto", "htdemucs_6s", "roformer")
HTDEMUCS_6S_CKPT = "5c90dfd2-34c22ccb.th"
CACHE_VERSION = 1
MIN_STEM_REL_RMS = 0.065
MIN_STEM_ACTIVE_SHARE = 0.035

INSTRUMENT_LABELS: dict[str, str] = {
    "piano": "Piano",
    "keys": "Keys",
    "guitar": "Guitar",
    "violin": "Violin",
    "cello": "Cello",
    "strings": "Strings",
    "synth": "Synth",
    "brass": "Brass",
    "winds": "Winds",
    "bass": "Bass",
    "vocals": "Vocals",
    "drums": "Drums",
    "harmony": "Harmony",
}


def _candidate_model_roots(job_dir: Path) -> list[Path]:
    roots: list[Path] = []
    env_root = os.environ.get("MUSICSCOPE_MODELS_DIR")
    if env_root:
        roots.append(Path(env_root))
    resolved = job_dir.resolve()
    if len(resolved.parents) >= 2:
        roots.append(resolved.parents[1] / "models")
    roots.append(ROOT / "models")
    return roots


def find_roformer_dir(job_dir: Path) -> Path | None:
    env_dir = os.environ.get("MUSICSCOPE_ROFORMER_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    for root in _candidate_model_roots(job_dir):
        candidate = root / "bs_roformer"
        if candidate.is_dir() and any(candidate.rglob("*.ckpt")):
            return candidate
    return None


def find_htdemucs_6s_ckpt(job_dir: Path) -> Path | None:
    """Locate a locally cached htdemucs_6s checkpoint without triggering downloads."""
    candidates: list[Path] = []
    torch_home = os.environ.get("TORCH_HOME")
    if torch_home:
        candidates.append(Path(torch_home) / "hub" / "checkpoints" / HTDEMUCS_6S_CKPT)
    for root in _candidate_model_roots(job_dir):
        candidates.append(root / "torch" / "hub" / "checkpoints" / HTDEMUCS_6S_CKPT)
    candidates.append(Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / HTDEMUCS_6S_CKPT)
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 20_000_000:
            return cand
    return None


def find_any_six_stem_asset(job_dir: Path) -> bool:
    return find_htdemucs_6s_ckpt(job_dir) is not None or find_roformer_dir(job_dir) is not None


def _fast_cache_file(src_path: Path, tag: str) -> Path:
    stat = src_path.stat()
    fname = f"{src_path.stem}.{tag}.{stat.st_size}.{stat.st_mtime_ns}.pt"
    preferred = src_path.parent / ".fast_cache" / fname
    try:
        preferred.parent.mkdir(parents=True, exist_ok=True)
        return preferred
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "musicscope_fast_cache" / fname
        fallback.parent.mkdir(parents=True, exist_ok=True)
        return fallback


def find_yourmt3_ckpt(job_dir: Path) -> Path | None:
    env_ckpt = os.environ.get("MUSICSCOPE_YOURMT3_CKPT")
    if env_ckpt and Path(env_ckpt).is_file():
        return Path(env_ckpt)
    for root in _candidate_model_roots(job_dir):
        candidate = root / "mt3" / "yourmt3" / "last.ckpt"
        if candidate.is_file() and candidate.stat().st_size > 50_000_000:
            return candidate
    return None


def _master_audio_path(job_dir: Path) -> Path | None:
    for name in ("original.wav", "original.flac", "original.mp3", "input"):
        candidate = job_dir / name
        if candidate.is_file():
            return candidate
    return None


def _file_stamp(path: Path) -> list[Any]:
    stat = path.stat()
    return [path.name, stat.st_size, stat.st_mtime_ns]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".stage-inst-", suffix=".json", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _measure_stem_stats(
    wav: np.ndarray,
    sr: int,
    orig_rms: float,
    orig_p95: float,
) -> tuple[dict[str, Any], np.ndarray, float]:
    hop = max(1, round(sr / 100))
    energy = np.einsum("ij,ij->i", wav, wav) / max(1, wav.shape[1])
    rms = math.sqrt(float(energy.mean(dtype=np.float64))) if len(energy) else 0.0
    samples = len(energy) // hop * hop
    env = np.sqrt(energy[:samples].reshape(-1, hop).mean(axis=1)) if samples else np.array([rms], dtype=np.float32)
    p95 = float(np.percentile(env, 95)) if len(env) else 0.0
    rel_rms = rms / max(orig_rms, 1e-8)
    share = float(np.mean(env > 0.015 * max(orig_p95, 1e-8))) if len(env) else 0.0
    stats = {
        "rms": round(rms, 6),
        "relRms": round(rel_rms, 5),
        "p95": round(p95, 6),
        "activeShare": round(share, 5),
        "active": bool(rel_rms >= MIN_STEM_REL_RMS and share >= MIN_STEM_ACTIVE_SHARE),
    }
    return stats, env.astype(np.float32, copy=False), max(p95, 1e-6)


def _fast_demix_roformer(
    model: Any,
    mix_stereo: np.ndarray,
    instruments: list[str],
    device: Any,
    *,
    chunk_size: int = 180224,
    batch_size: int = 2,
    overlap_ratio: float = 0.03,
) -> dict[str, np.ndarray]:
    """Run batched, constant-overlap-add BS-RoFormer-SW separation with async CPU OLA."""
    import torch

    orig_len = mix_stereo.shape[0]
    # Align chunk_size to STFT hop_length (512) so iSTFT preserves exact sample count.
    c = max(4096, (int(chunk_size) // 512) * 512)
    fade = max(2048, min(c // 3, (int(round(c * overlap_ratio)) // 512) * 512))
    step = max(1, c - fade)
    border = fade if orig_len > fade else 0
    if border > 0:
        padded = np.pad(mix_stereo, ((border, border), (0, 0)), mode="reflect")
    else:
        padded = mix_stereo
    total_len = padded.shape[0]

    # Raised-cosine fade window satisfies ramp + ramp[::-1] == 1 across every overlap.
    win = np.ones(c, dtype=np.float32)
    ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade, dtype=np.float32))).astype(np.float32)
    win[:fade] = ramp
    win[-fade:] = ramp[::-1]

    starts: list[int] = []
    pos = 0
    while pos < total_len:
        starts.append(pos)
        if pos + c >= total_len:
            break
        pos += step

    num_stems = len(instruments)
    result = np.zeros((num_stems, total_len, 2), dtype=np.float32)
    counter = np.zeros(total_len, dtype=np.float32)
    use_amp = device.type == "cuda"

    def _accumulate_batch(out_np: np.ndarray, batch_starts: list[int], lengths: list[int]) -> None:
        for bi, (s, ln) in enumerate(zip(batch_starts, lengths)):
            w = win.copy()
            if s == 0:
                w[:fade] = 1.0
            if s + c >= total_len:
                w[-fade:] = 1.0
            use_ln = min(ln, out_np.shape[-1])
            w_slice = w[:use_ln]
            seg = np.transpose(out_np[bi, :, :, :use_ln], (0, 2, 1))
            result[:, s : s + use_ln, :] += seg * w_slice[None, :, None]
            counter[s : s + use_ln] += w_slice

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=1) as ola_pool:
        prev_fut = None
        for b0 in range(0, len(starts), batch_size):
            batch_starts = starts[b0 : b0 + batch_size]
            batch_arr = np.zeros((len(batch_starts), 2, c), dtype=np.float32)
            lengths: list[int] = []
            for bi, s in enumerate(batch_starts):
                part = padded[s : s + c]
                ln = part.shape[0]
                lengths.append(ln)
                if ln < c:
                    pad_mode = "reflect" if ln > c // 2 + 1 else "constant"
                    part = np.pad(part, ((0, c - ln), (0, 0)), mode=pad_mode)
                batch_arr[bi] = part.T

            inp = torch.from_numpy(batch_arr).to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(inp)
            else:
                out = model(inp)
            if out.ndim == 3:
                out = out.unsqueeze(1)
            out_np = out.detach().float().cpu().numpy()  # (B, S, 2, C)
            del inp, out
            if prev_fut is not None:
                prev_fut.result()
            prev_fut = ola_pool.submit(_accumulate_batch, out_np, batch_starts, lengths)
        if prev_fut is not None:
            prev_fut.result()

    np.maximum(counter, 1e-8, out=counter)
    result /= counter[None, :, None]
    out_dict: dict[str, np.ndarray] = {}
    for idx, name in enumerate(instruments):
        out_dict[name] = result[idx, border : border + orig_len, :].astype(np.float32, copy=False)
    return out_dict


def save_roformer_stems(
    job_dir: Path,
    manifest: dict[str, Any],
    separated: dict[str, np.ndarray],
    sr: int,
    *,
    link_from: dict[str, Path] | None = None,
    max_workers: int = 2,
) -> None:
    """Persist separated 6-stem PCM_16 WAVs (hardlinking identical stems when possible) and manifest.json."""
    stems_dir = job_dir / "stems_6s"
    stems_dir.mkdir(parents=True, exist_ok=True)
    links = link_from or {}

    def _write_one(stem_name: str) -> None:
        dst = stems_dir / f"{stem_name}.wav"
        src = links.get(stem_name)
        if src is not None and src.is_file():
            try:
                if dst.exists():
                    dst.unlink()
                os.link(src, dst)
                return
            except OSError:
                pass
        wav = np.clip(separated[stem_name], -1.0, 1.0).astype(np.float32, copy=False)
        sf.write(dst, wav, sr, subtype="PCM_16")

    if max_workers <= 1:
        for stem_name in ROFORMER_STEMS:
            _write_one(stem_name)
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(ROFORMER_STEMS))) as io_pool:
            list(io_pool.map(_write_one, ROFORMER_STEMS))
    clean_manifest = {k: v for k, v in manifest.items() if not str(k).startswith("_")}
    _atomic_write_json(stems_dir / "manifest.json", clean_manifest)


def _build_fused_bs_roformer(orig: Any, device: Any) -> Any:
    """Wrap BS-RoFormer-SW with fused F.rms_norm, cached FP16 RoPE, and L2-friendly batched bmm."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _FastRMSNorm(nn.Module):
        def __init__(self, mod: Any) -> None:
            super().__init__()
            self.gamma = mod.gamma
            self.dim = int(mod.gamma.shape[0])

        def forward(self, x: Any) -> Any:
            return F.rms_norm(x, (self.dim,), self.gamma, eps=1e-5)

    class _FastRotaryEmbed(nn.Module):
        def __init__(self, mod: Any) -> None:
            super().__init__()
            self.orig = mod
            self._cache: dict[tuple[int, Any, Any], tuple[Any, Any]] = {}

        def _get_cs(self, seq_len: int, dev: Any, dtype: Any) -> tuple[Any, Any]:
            key = (seq_len, dev, dtype)
            cs = self._cache.get(key)
            if cs is not None:
                return cs
            with torch.no_grad():
                seq = self.orig.get_seq_pos(seq_len, device=dev, dtype=torch.float32)
                freqs = self.orig.forward(seq, seq_len=seq_len)
                ang = freqs[..., 0::2]
                c = ang.cos().to(dtype=dtype).unsqueeze(0).unsqueeze(0).contiguous()
                s = ang.sin().to(dtype=dtype).unsqueeze(0).unsqueeze(0).contiguous()
                self._cache[key] = (c, s)
                return c, s

        def rotate(self, t: Any) -> Any:
            c, s = self._get_cs(t.shape[-2], t.device, t.dtype)
            tr = t.reshape(*t.shape[:-1], -1, 2)
            x0, x1 = tr[..., 0], tr[..., 1]
            return torch.stack((x0 * c - x1 * s, x1 * c + x0 * s), dim=-1).reshape_as(t)

    class _FastAttention(nn.Module):
        def __init__(self, mod: Any, rope: Any) -> None:
            super().__init__()
            self.heads = mod.heads
            self.norm = _FastRMSNorm(mod.norm)
            self.to_qkv = mod.to_qkv
            self.to_gates = mod.to_gates
            self.to_out = mod.to_out[0]
            self.rotary = rope

        def forward(self, x: Any) -> Any:
            x = self.norm(x)
            b, n, _ = x.shape
            h = self.heads
            qkv = self.to_qkv(x).view(b, n, 3, h, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            if self.rotary is not None:
                q = self.rotary.rotate(q)
                k = self.rotary.rotate(k)
            out = F.scaled_dot_product_attention(q, k, v)
            gates = self.to_gates(x).transpose(1, 2).unsqueeze(-1).sigmoid()
            out = (out * gates).transpose(1, 2).reshape(b, n, -1)
            return self.to_out(out)

    class _FastFeedForward(nn.Module):
        def __init__(self, mod: Any) -> None:
            super().__init__()
            self.norm = _FastRMSNorm(mod.net[0])
            self.fc1 = mod.net[1]
            self.fc2 = mod.net[4]

        def forward(self, x: Any) -> Any:
            return self.fc2(F.gelu(self.fc1(self.norm(x))))

    class _FastBandSplit(nn.Module):
        def __init__(self, mod: Any) -> None:
            super().__init__()
            self.dim_inputs = mod.dim_inputs
            self.groups: list[tuple[int, int, int, int]] = []
            idx, offset, n = 0, 0, len(mod.dim_inputs)
            while idx < n:
                d = mod.dim_inputs[idx]
                j = idx
                while j < n and mod.dim_inputs[j] == d:
                    j += 1
                count = j - idx
                gi = len(self.groups)
                self.register_buffer(f"g_{gi}", torch.stack([mod.to_features[k][0].gamma.data for k in range(idx, j)], dim=0))
                self.register_buffer(f"w_{gi}", torch.stack([mod.to_features[k][1].weight.data.t() for k in range(idx, j)], dim=0))
                self.register_buffer(f"b_{gi}", torch.stack([mod.to_features[k][1].bias.data for k in range(idx, j)], dim=0))
                self.groups.append((gi, offset, count, d))
                offset += count * d
                idx = j

        def forward(self, x: Any) -> Any:
            b, t, _ = x.shape
            bt = b * t
            x2 = x.reshape(bt, -1)
            outs = []
            for gi, off, count, d in self.groups:
                seg = x2[:, off : off + count * d].reshape(bt, count, d)
                seg = F.rms_norm(seg, (d,), eps=1e-5) * getattr(self, f"g_{gi}").unsqueeze(0)
                out = torch.bmm(seg.transpose(0, 1), getattr(self, f"w_{gi}")).transpose(0, 1) + getattr(self, f"b_{gi}").unsqueeze(0)
                outs.append(out)
            return torch.cat(outs, dim=1).reshape(b, t, len(self.dim_inputs), -1)

    class _FastMaskEstimator(nn.Module):
        def __init__(self, mod: Any) -> None:
            super().__init__()
            self.dim_inputs = mod.dim_inputs
            n_bands = len(self.dim_inputs)
            self.register_buffer("w1", torch.stack([mod.to_freqs[i][0][0].weight.data.t() for i in range(n_bands)], dim=0).contiguous())
            self.register_buffer("b1", torch.stack([mod.to_freqs[i][0][0].bias.data for i in range(n_bands)], dim=0).contiguous())
            self.groups: list[tuple[int, int, int, int]] = []
            idx = 0
            while idx < n_bands:
                d = self.dim_inputs[idx]
                j = idx
                while j < n_bands and self.dim_inputs[j] == d:
                    j += 1
                count = j - idx
                gi = len(self.groups)
                self.register_buffer(f"w2_{gi}", torch.stack([mod.to_freqs[k][0][2].weight.data.t() for k in range(idx, j)], dim=0).contiguous())
                self.register_buffer(f"b2_{gi}", torch.stack([mod.to_freqs[k][0][2].bias.data for k in range(idx, j)], dim=0).contiguous())
                self.groups.append((gi, idx, count, d))
                idx = j

        def forward(self, x_ft: Any) -> Any:
            h = torch.tanh(torch.bmm(x_ft, self.w1) + self.b1.unsqueeze(1))
            parts = []
            for gi, b0, count, d in self.groups:
                y = F.glu(torch.bmm(h[b0 : b0 + count], getattr(self, f"w2_{gi}")) + getattr(self, f"b2_{gi}").unsqueeze(1), dim=-1)
                parts.append(y.transpose(0, 1).reshape(x_ft.shape[1], count * d))
            return torch.cat(parts, dim=-1)

    class _FastBSRoformer(nn.Module):
        def __init__(self, base: Any, dev: Any) -> None:
            super().__init__()
            self.audio_channels = base.audio_channels
            self.num_stems = base.num_stems
            self.stft_kwargs = base.stft_kwargs
            self.freq_slice = base.freq_slice
            self.freq_pad = base.freq_pad
            self.register_buffer("stft_window", base.stft_window_fn(device=dev))
            self.band_split = _FastBandSplit(base.band_split).half()
            time_rope = _FastRotaryEmbed(base.layers[0][0].layers[0][0].rotary_embed)
            freq_rope = _FastRotaryEmbed(base.layers[0][1].layers[0][0].rotary_embed)
            self.blocks = nn.ModuleList()
            for t_tr, f_tr in base.layers:
                t_layers = nn.ModuleList([nn.ModuleList([_FastAttention(a, time_rope), _FastFeedForward(ff)]) for a, ff in t_tr.layers])
                f_layers = nn.ModuleList([nn.ModuleList([_FastAttention(a, freq_rope), _FastFeedForward(ff)]) for a, ff in f_tr.layers])
                self.blocks.append(nn.ModuleList([t_layers, f_layers]).half())
            self.final_norm = _FastRMSNorm(base.final_norm).half()
            self.mask_estimators = nn.ModuleList([_FastMaskEstimator(me).half() for me in base.mask_estimators])

        def forward(self, raw_audio: Any) -> Any:
            b, ch, n_samp = raw_audio.shape
            stft_c = torch.stft(raw_audio.reshape(b * ch, n_samp), **self.stft_kwargs, window=self.stft_window, return_complex=True)
            stft_c = stft_c.view(b, ch, stft_c.shape[1], stft_c.shape[2])[:, :, self.freq_slice, :]
            stft_r = torch.view_as_real(stft_c).permute(0, 2, 1, 3, 4).reshape(b, -1, stft_c.shape[3], 2)
            f_ch, t_len = stft_r.shape[1], stft_r.shape[2]
            x = stft_r.permute(0, 2, 1, 3).reshape(b, t_len, f_ch * 2).half()
            x = self.band_split(x)
            f_bands, dim = x.shape[2], x.shape[3]
            for t_layers, f_layers in self.blocks:
                xt = x.transpose(1, 2).reshape(b * f_bands, t_len, dim)
                for attn, ff in t_layers:
                    xt = xt + attn(xt)
                    xt = xt + ff(xt)
                xf = xt.view(b, f_bands, t_len, dim).transpose(1, 2).reshape(b * t_len, f_bands, dim)
                for attn, ff in f_layers:
                    xf = xf + attn(xf)
                    xf = xf + ff(xf)
                x = xf.view(b, t_len, f_bands, dim)
            x = self.final_norm(x)
            x_ft = x.reshape(b * t_len, f_bands, dim).transpose(0, 1).contiguous()
            stft_cplx = torch.view_as_complex(stft_r)
            stems = []
            for me in self.mask_estimators:
                m = me(x_ft).float().view(b, t_len, f_ch, 2).permute(0, 2, 1, 3).contiguous()
                stems.append(stft_cplx * torch.view_as_complex(m))
            stft_out = torch.stack(stems, dim=1)
            stft_out = stft_out.view(b, self.num_stems, -1, ch, t_len).permute(0, 1, 3, 2, 4).reshape(b * self.num_stems * ch, -1, t_len)
            if self.freq_pad != (0, 0):
                stft_out = F.pad(stft_out, (0, 0, *self.freq_pad))
            recon = torch.istft(stft_out, **self.stft_kwargs, window=self.stft_window, return_complex=False)
            return recon.view(b, self.num_stems, ch, -1)

    return _FastBSRoformer(orig, device).to(device).eval()


def _demix_htdemucs_6s(
    model: Any,
    mix_stereo: np.ndarray,
    sr: int,
    device: Any,
    *,
    batch_size: int = 8,
    overlap_ratio: float = 0.03,
) -> dict[str, np.ndarray]:
    """Run batched FP16 htdemucs_6s 6-stem separation with async CPU overlap-add."""
    import torch

    orig_len = mix_stereo.shape[0]
    seg_len = int(round(float(model.segment) * sr))
    fade = max(1024, int(round(seg_len * overlap_ratio)))
    step = max(1, seg_len - fade)
    border = fade if orig_len > fade else 0
    padded = np.pad(mix_stereo, ((border, border), (0, 0)), mode="reflect") if border > 0 else mix_stereo
    total_len = padded.shape[0]

    win = np.ones(seg_len, dtype=np.float32)
    ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade, dtype=np.float32))).astype(np.float32)
    win[:fade] = ramp
    win[-fade:] = ramp[::-1]

    starts: list[int] = []
    pos = 0
    while pos < total_len:
        starts.append(pos)
        if pos + seg_len >= total_len:
            break
        pos += step

    sources = list(model.sources)
    result = np.zeros((len(sources), total_len, 2), dtype=np.float32)
    counter = np.zeros(total_len, dtype=np.float32)
    use_amp = device.type == "cuda"

    def _accumulate(pred_np: np.ndarray, b_starts: list[int], lengths: list[int]) -> None:
        for bi, (s, ln) in enumerate(zip(b_starts, lengths)):
            w = win.copy()
            if s == 0:
                w[:fade] = 1.0
            if s + seg_len >= total_len:
                w[-fade:] = 1.0
            use_ln = min(ln, pred_np.shape[-1])
            w_slice = w[:use_ln]
            result[:, s : s + use_ln, :] += np.transpose(pred_np[bi, :, :, :use_ln], (0, 2, 1)) * w_slice[None, :, None]
            counter[s : s + use_ln] += w_slice

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=1) as ola_pool:
        prev_fut = None
        for b0 in range(0, len(starts), batch_size):
            b_starts = starts[b0 : b0 + batch_size]
            batch_arr = np.zeros((len(b_starts), 2, seg_len), dtype=np.float32)
            lengths: list[int] = []
            for bi, s in enumerate(b_starts):
                part = padded[s : s + seg_len]
                ln = part.shape[0]
                lengths.append(ln)
                if ln < seg_len:
                    pad_mode = "reflect" if ln > seg_len // 2 + 1 else "constant"
                    part = np.pad(part, ((0, seg_len - ln), (0, 0)), mode=pad_mode)
                batch_arr[bi] = part.T
            if use_amp:
                # Keep input FP32 so torch.stft uses native FP32 cuFFT while Conv/Transformer autocast to FP16.
                inp = torch.from_numpy(batch_arr).to(device, dtype=torch.float32, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred = model(inp)
            else:
                inp = torch.from_numpy(batch_arr).to(device)
                pred = model(inp)
            pred_np = pred.detach().float().cpu().numpy()
            del inp, pred
            if prev_fut is not None:
                prev_fut.result()
            prev_fut = ola_pool.submit(_accumulate, pred_np, b_starts, lengths)
        if prev_fut is not None:
            prev_fut.result()

    np.maximum(counter, 1e-8, out=counter)
    result /= counter[None, :, None]
    return {name: result[idx, border : border + orig_len, :].astype(np.float32, copy=False) for idx, name in enumerate(sources)}


def _demix_htdemucs_6s_gpu(
    model: Any,
    mix_stereo: np.ndarray,
    sr: int,
    device: Any,
    *,
    batch_size: int = 5,
    fade: int = 1024,
    batch0_event: Any = None,
) -> tuple[dict[str, Any], tuple[np.ndarray, float, float], dict[str, Any], dict[str, tuple[np.ndarray, float]], Any]:
    """Run uniform-batch FP16 htdemucs_6s with 100% on-GPU OLA and 100 Hz envelope extraction."""
    import torch
    import torch.nn.functional as F

    orig_len = mix_stereo.shape[0]
    seg_len = int(round(float(model.segment) * sr))
    fade = max(512, min(int(fade), seg_len // 8))
    step = max(1, seg_len - fade)

    starts: list[int] = []
    pos = 0
    while pos < orig_len:
        starts.append(pos)
        if pos + seg_len >= orig_len:
            break
        pos += step

    sources = list(model.sources)
    num_stems = len(sources)
    hop = max(1, round(sr / 100))

    with torch.inference_mode():
        # Single host->device copy of stereo mix (2, orig_len) float32
        mix_t = torch.from_numpy(np.ascontiguousarray(mix_stereo.T)).to(device, dtype=torch.float32, non_blocking=True)
        # Measure original mix RMS / 100 Hz envelope on GPU (~0.5ms)
        orig_energy = (mix_t * mix_t).mean(dim=0)
        orig_rms = math.sqrt(float(orig_energy.mean().item())) if orig_len else 1e-8
        n_env_s = (orig_len // hop) * hop
        if n_env_s > 0:
            orig_env_t = torch.sqrt(orig_energy[:n_env_s].view(-1, hop).mean(dim=1))
            orig_p95 = float(torch.quantile(orig_env_t, 0.95).item())
            orig_env_np = orig_env_t.cpu().numpy().astype(np.float32, copy=False)
        else:
            orig_p95 = orig_rms
            orig_env_np = np.array([orig_rms], dtype=np.float32)
        orig_rms_safe = max(orig_rms, 1e-8)
        orig_p95_safe = max(orig_p95, 1e-8)

        # Raised-cosine fade window on GPU
        win_full = torch.ones(seg_len, device=device, dtype=torch.float32)
        ramp = 0.5 - 0.5 * torch.cos(torch.linspace(0.0, math.pi, fade, device=device, dtype=torch.float32))
        win_full[:fade] = ramp
        win_full[-fade:] = torch.flip(ramp, (0,))

        result_gpu = torch.zeros((num_stems, 2, orig_len), device=device, dtype=torch.float16)
        counter_gpu = torch.zeros(orig_len, device=device, dtype=torch.float32)
        batch_buf = torch.zeros((batch_size, 2, seg_len), device=device, dtype=torch.float32)

        for b0 in range(0, len(starts), batch_size):
            b_starts = starts[b0 : b0 + batch_size]
            real_b = len(b_starts)
            lengths: list[int] = []
            for bi, s in enumerate(b_starts):
                end_s = min(orig_len, s + seg_len)
                ln = end_s - s
                lengths.append(ln)
                if ln == seg_len:
                    batch_buf[bi].copy_(mix_t[:, s:end_s])
                else:
                    batch_buf[bi, :, :ln].copy_(mix_t[:, s:end_s])
                    if ln > seg_len // 2 + 1:
                        pad_tail = F.pad(mix_t[:, s:end_s].unsqueeze(0), (0, seg_len - ln), mode="reflect")[0]
                        batch_buf[bi].copy_(pad_tail)
                    else:
                        batch_buf[bi, :, ln:].zero_()
            if real_b < batch_size:
                batch_buf[real_b:].zero_()

            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred = model(batch_buf)  # (batch_size, S, 2, seg_len)
            if b0 == 0 and batch0_event is not None:
                torch.cuda.synchronize()
                batch0_event.set()

            for bi in range(real_b):
                s = b_starts[bi]
                ln = lengths[bi]
                use_ln = min(ln, pred.shape[-1])
                w = win_full[:use_ln]
                if s == 0 or s + seg_len >= orig_len:
                    w = w.clone()
                    if s == 0:
                        w[: min(fade, use_ln)] = 1.0
                    if s + seg_len >= orig_len:
                        w[max(0, use_ln - fade) :] = 1.0
                result_gpu[:, :, s : s + use_ln].add_((pred[bi, :, :, :use_ln].float() * w.view(1, 1, -1)).half())
                counter_gpu[s : s + use_ln].add_(w)
            del pred

        orig_mono_gpu = mix_t.mean(dim=0).contiguous()
        del batch_buf, mix_t, win_full
        inv_cnt = (1.0 / torch.clamp(counter_gpu, min=1e-8)).view(1, 1, -1)
        # Normalize stems in-place and extract all 6 envelopes + RMS in one GPU pass (zero per-stem CUDA syncs).
        stems_gpu: dict[str, Any] = {}
        stats: dict[str, Any] = {}
        stem_envs: dict[str, tuple[np.ndarray, float]] = {}
        rms_list: list[Any] = []
        env_list: list[Any] = []
        for idx, name in enumerate(sources):
            st_f = torch.clamp(result_gpu[idx].float() * inv_cnt[0], -1.0, 1.0)
            st_e = (st_f * st_f).mean(dim=0)
            rms_list.append(st_e.mean() if orig_len else torch.zeros((), device=device))
            if n_env_s > 0:
                env_list.append(torch.sqrt(st_e[:n_env_s].view(-1, hop).mean(dim=1)))
            stems_gpu[name] = st_f.half()
        rms_all_np = np.sqrt(np.maximum(0.0, torch.stack(rms_list).cpu().numpy().astype(np.float64)))
        envs_all_np = torch.stack(env_list).cpu().numpy().astype(np.float32, copy=False) if n_env_s > 0 else None
        for idx, name in enumerate(sources):
            s_rms = float(rms_all_np[idx])
            if envs_all_np is not None:
                env_np = np.ascontiguousarray(envs_all_np[idx])
                s_p95 = float(np.percentile(env_np, 95))
                s_share = float(np.mean(env_np > (0.015 * orig_p95_safe)))
            else:
                s_p95 = s_rms
                s_share = float(s_rms > 0.015 * orig_p95_safe)
                env_np = np.array([s_rms], dtype=np.float32)
            rel_rms = s_rms / orig_rms_safe
            stats[name] = {
                "rms": round(s_rms, 6),
                "relRms": round(rel_rms, 5),
                "p95": round(s_p95, 6),
                "activeShare": round(s_share, 5),
                "active": bool(rel_rms >= MIN_STEM_REL_RMS and s_share >= MIN_STEM_ACTIVE_SHARE),
            }
            stem_envs[name] = (env_np, max(s_p95, 1e-6))
        del result_gpu, counter_gpu, inv_cnt, rms_list, env_list
    return stems_gpu, (orig_env_np, orig_rms, orig_p95_safe), stats, stem_envs, orig_mono_gpu


def ensure_six_stems(
    job_dir: Path,
    *,
    separator: str = "auto",
    allow_compute: bool = True,
    mix_audio: tuple[np.ndarray, int] | None = None,
    return_audio: bool = False,
    return_gpu: bool = False,
    write_wavs: bool = True,
    batch0_event: Any = None,
    cached_model: Any = None,
    return_model_box: list[Any] | None = None,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray] | None] | None:
    """Return cached 6-stem separation manifest, computing with htdemucs_6s (fast) or BS-RoFormer-SW."""
    master = _master_audio_path(job_dir)
    if master is None:
        return (None, None) if return_audio else None
    stems_dir = job_dir / "stems_6s"
    manifest_path = stems_dir / "manifest.json"
    stamp = _file_stamp(master)

    if manifest_path.is_file():
        try:
            cached = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and cached.get("version") == CACHE_VERSION
                and cached.get("stamp") == stamp
                and all((stems_dir / f"{s}.wav").is_file() for s in ROFORMER_STEMS)
            ):
                return (cached, None) if return_audio else cached
        except (OSError, ValueError):
            pass

    if not allow_compute:
        return (None, None) if return_audio else None

    env_sep = os.environ.get("MUSICSCOPE_SEPARATOR", "").strip().lower()
    choice = separator if separator != "auto" else (env_sep if env_sep in ("htdemucs_6s", "roformer") else "auto")
    d6_ckpt = find_htdemucs_6s_ckpt(job_dir)
    rof_dir = find_roformer_dir(job_dir)
    if choice == "auto":
        choice = "htdemucs_6s" if d6_ckpt is not None else ("roformer" if rof_dir is not None else "")
    if choice == "htdemucs_6s" and d6_ckpt is None:
        choice = "roformer" if rof_dir is not None else ""
    if choice == "roformer" and rof_dir is None:
        choice = "htdemucs_6s" if d6_ckpt is not None else ""
    if not choice:
        return (None, None) if return_audio else None

    import torch

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True

    if mix_audio is not None:
        mix, sr = mix_audio
        if mix.ndim == 1:
            mix = np.stack([mix, mix], axis=1)
        elif mix.shape[1] == 1:
            mix = np.repeat(mix, 2, axis=1)
        mix = mix.astype(np.float32, copy=False)
    else:
        mix, sr = sf.read(master, dtype="float32", always_2d=True)
        if mix.shape[1] == 1:
            mix = np.repeat(mix, 2, axis=1)

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device.type == "cuda" else 0.0
    separated: dict[str, np.ndarray] | None = None
    sep_label = choice

    if choice == "htdemucs_6s" and d6_ckpt is not None:
        # Disable cuDNN autotuning so shorter tail batches do not stall for 2-3s re-benchmarking.
        prev_bench = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = False
        try:
            d6_model = cached_model
            if d6_model is not None:
                d6_model = d6_model.to(device).eval()
            mod_cache = _fast_cache_file(d6_ckpt, "fp16_mod_v3") if (d6_model is None and device.type == "cuda") else None
            if d6_model is None and mod_cache is not None and mod_cache.is_file():
                try:
                    d6_model = torch.load(mod_cache, map_location="cpu", weights_only=False, mmap=True).to(device).eval()
                except Exception:
                    d6_model = None
                    mod_cache.unlink(missing_ok=True)
            if d6_model is None:
                cache_pt = _fast_cache_file(d6_ckpt, "fp16_meta_v2") if device.type == "cuda" else None
                if cache_pt is not None and cache_pt.is_file():
                    try:
                        pkg = torch.load(cache_pt, map_location="cpu", weights_only=False, mmap=True)
                        with torch.device("meta"):
                            d6_model = pkg["klass"](*pkg["args"], **pkg["kwargs"])
                        d6_model.load_state_dict(pkg["state"], assign=True)
                        d6_model = d6_model.to(device).eval()
                    except Exception:
                        d6_model = None
                        cache_pt.unlink(missing_ok=True)
                if d6_model is None:
                    raw_pkg = torch.load(d6_ckpt, map_location="cpu", weights_only=False)
                    d6_model = raw_pkg["klass"](*raw_pkg["args"], **raw_pkg["kwargs"])
                    d6_model.load_state_dict(raw_pkg["state"])
                    if device.type == "cuda":
                        for name, sub in d6_model.named_children():
                            if name not in ("stft",):
                                sub.half()
                    del raw_pkg
                    d6_model = d6_model.to(device).eval()
                if device.type == "cuda" and mod_cache is not None:
                    try:
                        tmp_mod = mod_cache.with_suffix(".tmp")
                        torch.save(d6_model.cpu(), tmp_mod)
                        os.replace(tmp_mod, mod_cache)
                        d6_model = d6_model.to(device).eval()
                    except OSError:
                        d6_model = d6_model.to(device).eval()

            # Ultra-fast GPU-resident path: uniform bsz=5 + on-GPU OLA + on-GPU 100 Hz envelopes!
            if device.type == "cuda" and return_gpu and not write_wavs:
                base_bsz = 5 if vram_gb >= 6.0 else (4 if vram_gb >= 3.5 else 2)
                gpu_res = None
                for bsz in (base_bsz, max(2, base_bsz // 2), 1):
                    try:
                        gpu_res = _demix_htdemucs_6s_gpu(
                            d6_model, mix, sr, device, batch_size=bsz, fade=1024, batch0_event=batch0_event,
                        )
                        break
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                if gpu_res is not None:
                    if return_model_box is not None:
                        return_model_box.append(d6_model)
                    else:
                        del d6_model
                    stems_gpu, orig_env_tup, stats_gpu, stem_envs_gpu, orig_mono_gpu = gpu_res
                    manifest_gpu = {
                        "version": CACHE_VERSION,
                        "separator": "htdemucs_6s",
                        "sampleRate": sr,
                        "duration": round(len(mix) / sr, 4),
                        "stamp": stamp,
                        "stems": stats_gpu,
                        "elapsedSeconds": round(time.perf_counter() - t0, 2),
                        "_envelopes": stem_envs_gpu,
                        "_orig_env": orig_env_tup,
                        "_gpu_stems": stems_gpu,
                        "_orig_mono_gpu": orig_mono_gpu,
                    }
                    return (manifest_gpu, None) if return_audio else manifest_gpu

            base_bsz = 5 if vram_gb >= 6.0 else (4 if vram_gb >= 3.5 else 2)
            for bsz in (base_bsz, max(2, base_bsz // 2), 1):
                try:
                    separated = _demix_htdemucs_6s(d6_model, mix, sr, device, batch_size=bsz, overlap_ratio=0.01)
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
            if separated is None:
                d6_model = d6_model.float().to("cpu").eval()
                separated = _demix_htdemucs_6s(d6_model, mix, sr, torch.device("cpu"), batch_size=1, overlap_ratio=0.01)
            del d6_model
        finally:
            torch.backends.cudnn.benchmark = prev_bench
        sep_label = "htdemucs_6s"
    else:
        try:
            import bs_roformer
            from bs_roformer.inference import SafeLoaderWithTuple
            from ml_collections import ConfigDict
            import yaml
        except ImportError:
            return (None, None) if return_audio else None

        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        ckpt_path, config_path = bs_roformer.ensure_model_assets(
            bs_roformer.DEFAULT_MODEL, models_dir=rof_dir, download_missing=False
        )
        with open(config_path, "r", encoding="utf-8") as handle:
            config = ConfigDict(yaml.load(handle, Loader=SafeLoaderWithTuple))

        base_model = bs_roformer.get_model_from_config("bs_roformer", config)
        ckpt_file = Path(ckpt_path)
        cache_pt = _fast_cache_file(ckpt_file, "fused_fp16_v1") if device.type == "cuda" else None
        if device.type == "cuda" and cache_pt is not None and cache_pt.is_file():
            model = _build_fused_bs_roformer(base_model, device)
            del base_model
            sd = torch.load(cache_pt, map_location="cpu", weights_only=True, mmap=True)
            model.load_state_dict(sd)
            model = model.to(device).eval()
        else:
            try:
                state = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
            except TypeError:
                state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state" in state:
                state = state["state"]
            base_model.load_state_dict(state)
            if device.type == "cuda":
                model = _build_fused_bs_roformer(base_model, device)
                del base_model
                if cache_pt is not None:
                    try:
                        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, cache_pt)
                    except OSError:
                        pass
            else:
                model = base_model.to(device).eval()

        instruments = list(config.training.instruments)
        env_chunk = os.environ.get("MUSICSCOPE_ROFORMER_CHUNK_SIZE")
        base_chunk = int(env_chunk) if env_chunk else 180224
        base_bsz = 6 if vram_gb >= 6.0 else (3 if vram_gb >= 3.5 else 1)
        attempts = [(device, base_chunk, base_bsz), (device, base_chunk, 2), (device, base_chunk, 1), (device, 131072, 1)]
        for dev, cs, bsz in attempts:
            try:
                separated = _fast_demix_roformer(model, mix, instruments, dev, chunk_size=cs, batch_size=bsz)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        if separated is None:
            device = torch.device("cpu")
            model = model.float().to(device).eval()
            separated = _fast_demix_roformer(model, mix, instruments, device, chunk_size=131072, batch_size=1)
        del model
        sep_label = "bs_roformer_sw"

    orig_energy = np.einsum("ij,ij->i", mix, mix) / mix.shape[1]
    orig_rms = math.sqrt(float(orig_energy.mean(dtype=np.float64))) if len(orig_energy) else 1e-8
    hop = max(1, round(sr / 100))
    samples = len(orig_energy) // hop * hop
    orig_env = np.sqrt(orig_energy[:samples].reshape(-1, hop).mean(axis=1)) if samples else np.array([orig_rms])
    orig_p95 = float(np.percentile(orig_env, 95)) if len(orig_env) else 1e-8

    clipped: dict[str, np.ndarray] = {}
    for stem_name in ROFORMER_STEMS:
        clipped[stem_name] = np.clip(separated[stem_name][: len(mix)], -1.0, 1.0).astype(np.float32, copy=False)

    def _measure_one(stem_name: str) -> tuple[str, dict[str, Any], np.ndarray, float]:
        wav = clipped[stem_name]
        if write_wavs:
            sf.write(stems_dir / f"{stem_name}.wav", wav, sr, subtype="PCM_16")
        st, env, p95 = _measure_stem_stats(wav, sr, orig_rms, orig_p95)
        return stem_name, st, env, p95

    if write_wavs:
        stems_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {}
    stem_envs: dict[str, tuple[np.ndarray, float]] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(ROFORMER_STEMS))) as io_pool:
        for stem_name, st, env, p95 in io_pool.map(_measure_one, ROFORMER_STEMS):
            stats[stem_name] = st
            stem_envs[stem_name] = (env, p95)

    del separated
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    manifest = {
        "version": CACHE_VERSION,
        "separator": sep_label,
        "sampleRate": sr,
        "duration": round(len(mix) / sr, 4),
        "stamp": stamp,
        "stems": stats,
        "elapsedSeconds": round(time.perf_counter() - t0, 2),
    }
    if write_wavs:
        _atomic_write_json(manifest_path, manifest)
    if return_audio:
        manifest["_envelopes"] = stem_envs
        manifest["_orig_env"] = (orig_env.astype(np.float32, copy=False), orig_rms, max(orig_p95, 1e-8))
        return manifest, clipped
    return manifest


def ensure_roformer_stems(
    job_dir: Path,
    *,
    allow_compute: bool = True,
    mix_audio: tuple[np.ndarray, int] | None = None,
    return_audio: bool = False,
    write_wavs: bool = True,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray] | None] | None:
    """Backward-compatible wrapper invoking BS-RoFormer-SW 6-stem separation."""
    return ensure_six_stems(
        job_dir,
        separator="roformer",
        allow_compute=allow_compute,
        mix_audio=mix_audio,
        return_audio=return_audio,
        write_wavs=write_wavs,
    )


def _patch_yourmt3_fast_moe(ymt3: Any, device: Any, dtype: Any) -> int:
    """Replace MixtralSparseMoeBlock, uncached RoPE, and manual Perceiver attention with sparse/fused CUDA kernels."""
    if getattr(ymt3, "_fast_moe_patched", False):
        return 0
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from mt3_infer.models.yourmt3.model.ff_layer import MixtralSparseMoeBlock
    from mt3_infer.models.yourmt3.model.perceiver_mod import PerceiverAlibiSelfAttention
    from mt3_infer.models.yourmt3.model.RoPE.RoPE import RotaryEmbedding

    class _FastMixtralMoe(nn.Module):
        def __init__(self, orig: Any) -> None:
            super().__init__()
            self.hidden_dim = orig.hidden_dim
            self.num_experts = orig.num_experts
            self.top_k = orig.top_k
            self.gate = orig.gate
            self.act_fn = orig.experts[0].act_fn
            self.ffn_dim = orig.experts[0].ffn_dim
            w1g = torch.stack(
                [torch.cat([e.w1.weight.data, e.gate.weight.data], dim=0).t() for e in orig.experts],
                dim=0,
            ).contiguous()
            w2 = torch.stack([e.w2.weight.data.t() for e in orig.experts], dim=0).contiguous()
            self.register_buffer("w1g", w1g)
            self.register_buffer("w2", w2)

        def forward(self, hidden_states: Any) -> tuple[Any, Any]:
            bsz, seq_len, hidden_dim = hidden_states.shape
            x = hidden_states.reshape(-1, hidden_dim)
            router_logits = self.gate(x)
            rw = F.softmax(router_logits, dim=1, dtype=torch.float32)
            rw, sel = torch.topk(rw, self.top_k, dim=-1)
            rw = (rw / rw.sum(dim=-1, keepdim=True)).to(x.dtype)
            # Token-grouped sparse top-k dispatch (4x fewer FLOPs & VRAM than dense all-expert eval, bit-exact).
            flat_exp = sel.reshape(-1)
            order = torch.argsort(flat_exp)
            counts = torch.bincount(flat_exp[order], minlength=self.num_experts).tolist()
            tok_idx = order // self.top_k
            x_sorted = x.index_select(0, tok_idx)
            out_sorted = torch.empty_like(x_sorted)
            off = 0
            for e_id, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                xc = x_sorted[off : off + cnt]
                h = torch.mm(xc, self.w1g[e_id]).view(cnt, 2, self.ffn_dim)
                mid = self.act_fn(h[:, 0, :]) * h[:, 1, :]
                out_sorted[off : off + cnt] = torch.mm(mid, self.w2[e_id])
                off += cnt
            out_sorted.mul_(rw.reshape(-1).index_select(0, order).unsqueeze(-1))
            final = torch.zeros_like(x)
            final.index_add_(0, tok_idx, out_sorted)
            return final.view(bsz, seq_len, hidden_dim), router_logits

    class _FastRotaryWrap(nn.Module):
        def __init__(self, orig: Any) -> None:
            super().__init__()
            self.orig = orig
            self.freqs_for = orig.freqs_for
            self._cache: dict[tuple[int, Any, Any], tuple[Any, Any, int]] = {}

        def apply_rotary_custom(self, t: Any) -> Any:
            seq_len = t.shape[-2]
            key = (seq_len, t.device, t.dtype)
            cs = self._cache.get(key)
            if cs is None:
                with torch.no_grad():
                    if self.freqs_for == "pixel":
                        freqs = self.orig.get_axial_freqs(seq_len)
                    else:
                        seq = self.orig.get_seq_pos(seq_len, device=t.device, dtype=torch.float32)
                        freqs = self.orig.forward(seq, seq_len=seq_len)
                    ang = freqs[..., 0::2].float()
                    c = ang.cos().to(device=t.device, dtype=t.dtype)
                    s = ang.sin().to(device=t.device, dtype=t.dtype)
                    while c.ndim < t.ndim - 1:
                        c = c.unsqueeze(0)
                        s = s.unsqueeze(0)
                    cs = (c.contiguous(), s.contiguous(), int(freqs.shape[-1]))
                    self._cache[key] = cs
            c, s, rot_dim = cs
            if rot_dim == t.shape[-1]:
                tr = t.reshape(*t.shape[:-1], -1, 2)
                x0, x1 = tr[..., 0], tr[..., 1]
                return torch.stack((x0 * c - x1 * s, x1 * c + x0 * s), dim=-1).reshape_as(t)
            t_rot, t_pass = t[..., :rot_dim], t[..., rot_dim:]
            tr = t_rot.reshape(*t_rot.shape[:-1], -1, 2)
            x0, x1 = tr[..., 0], tr[..., 1]
            out = torch.stack((x0 * c - x1 * s, x1 * c + x0 * s), dim=-1).reshape_as(t_rot)
            return torch.cat((out, t_pass), dim=-1)

    class _FastPerceiverAttn(nn.Module):
        def __init__(self, orig: Any, rope_map: dict[int, Any]) -> None:
            super().__init__()
            self.num_heads = orig.num_heads
            self.qk_channels_per_head = orig.qk_channels_per_head
            self.v_channels_per_head = orig.v_channels_per_head
            self.layernorm1 = orig.layernorm1
            self.layernorm2 = orig.layernorm2
            self.query = orig.query
            self.key = orig.key
            self.value = orig.value
            self.alibi_bias = orig.alibi_bias
            self.rotary_emb = rope_map.get(id(orig.rotary_emb), orig.rotary_emb) if orig.rotary_emb is not None else None
            self.rope_apply_to_keys = orig.rope_apply_to_keys

        def forward(
            self,
            hidden_states: Any,
            attention_mask: Any = None,
            head_mask: Any = None,
            inputs: Any = None,
            inputs_mask: Any = None,
            output_attentions: bool = False,
        ) -> tuple[Any, ...]:
            hs = self.layernorm1(hidden_states)
            is_cross = inputs is not None
            kv_in = self.layernorm2(inputs) if is_cross else hs
            q = self.query(hs)
            k = self.key(kv_in)
            v = self.value(kv_in)
            mask = inputs_mask if is_cross else attention_mask
            b, tq, _ = q.shape
            tk = k.shape[1]
            q = q.view(b, tq, self.num_heads, self.qk_channels_per_head).transpose(1, 2)
            k = k.view(b, tk, self.num_heads, self.qk_channels_per_head).transpose(1, 2)
            v = v.view(b, tk, self.num_heads, self.v_channels_per_head).transpose(1, 2)
            if self.rotary_emb is not None:
                q = self.rotary_emb.apply_rotary_custom(q)
                if self.rope_apply_to_keys:
                    k = self.rotary_emb.apply_rotary_custom(k)
            if self.alibi_bias is None and head_mask is None and not output_attentions:
                ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                ctx = ctx.transpose(1, 2).reshape(b, tq, self.num_heads * self.v_channels_per_head)
                return (ctx,)
            scores = torch.matmul(q, k.transpose(-1, -2))
            if self.alibi_bias is not None:
                scores = scores + self.alibi_bias(tq, tk)
            scores = scores / math.sqrt(self.qk_channels_per_head)
            if mask is not None:
                scores = scores + mask
            probs = F.softmax(scores, dim=-1)
            if head_mask is not None:
                probs = probs * head_mask
            ctx = torch.matmul(probs, v).transpose(1, 2).reshape(b, tq, self.num_heads * self.v_channels_per_head)
            return (ctx, probs) if output_attentions else (ctx,)

    rope_map = {id(m): _FastRotaryWrap(m) for m in ymt3.modules() if isinstance(m, RotaryEmbedding)}

    def _walk(mod: Any) -> int:
        patched = 0
        for name, child in list(mod.named_children()):
            if isinstance(child, MixtralSparseMoeBlock):
                setattr(mod, name, _FastMixtralMoe(child).to(device=device, dtype=dtype))
                patched += 1
            elif isinstance(child, PerceiverAlibiSelfAttention):
                setattr(mod, name, _FastPerceiverAttn(child, rope_map))
                patched += 1
            else:
                patched += _walk(child)
        return patched

    patched_n = _walk(ymt3)
    if getattr(ymt3, "pre_encoder", None) is not None and getattr(device, "type", str(device)) == "cuda":
        try:
            ymt3.pre_encoder.to(memory_format=torch.channels_last)
        except Exception:
            pass
    ymt3._fast_moe_patched = True
    return patched_n


def _save_yourmt3_bf16_adapter_cache(adapter: Any, cache_pt: Path) -> None:
    """Persist direct BF16 unpatched YourMT3+ adapter for 0.07s cold loads."""
    import torch

    try:
        # Convert heavy submodules to BF16 before pickling (94 MB vs 561 MB training ckpt).
        for attr in ("pre_encoder", "encoder", "pre_decoder", "decoder", "lm_head", "embed_tokens"):
            sub = getattr(adapter.model, attr, None)
            if sub is not None:
                sub.to(dtype=torch.bfloat16)
        orig_dev = getattr(adapter, "device_str", "cpu")
        adapter.model.to("cpu")
        adapter.device_str = "cpu"
        tmp_pt = cache_pt.with_suffix(".tmp")
        torch.save(adapter, tmp_pt)
        os.replace(tmp_pt, cache_pt)
        if orig_dev != "cpu":
            adapter.model.to(orig_dev)
            adapter.device_str = orig_dev
    except Exception:
        pass


def _load_yourmt3_fast(ckpt: Path, device: str) -> Any:
    """Load YourMT3+ via direct pickled BF16 adapter cache (0.07s CPU load vs 3.8s rebuild)."""
    import mt3_infer
    import torch

    use_bf16 = device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    adapter_cache = _fast_cache_file(ckpt, "bf16_adapter_v2") if use_bf16 else None
    if adapter_cache is not None and adapter_cache.is_file():
        try:
            ad = torch.load(adapter_cache, map_location="cpu", weights_only=False)
            if device != "cpu":
                ad.model.to(device)
                ad.device_str = device
            return ad
        except Exception:
            adapter_cache.unlink(missing_ok=True)

    cache_pt = _fast_cache_file(ckpt, "stripped_bf16_v1") if use_bf16 else None

    orig_load = torch.load

    def _mmap_load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("mmap", True)
        try:
            return orig_load(*args, **kwargs)
        except Exception:
            kwargs.pop("mmap", None)
            return orig_load(*args, **kwargs)

    adapter = None
    if cache_pt is not None and cache_pt.is_file():
        torch.load = _mmap_load  # type: ignore[assignment]
        try:
            adapter = mt3_infer.load_model("yourmt3", checkpoint_path=str(cache_pt), device=device, auto_download=False)
        except Exception:
            cache_pt.unlink(missing_ok=True)
            adapter = None
        finally:
            torch.load = orig_load  # type: ignore[assignment]

    if adapter is None:
        torch.load = _mmap_load  # type: ignore[assignment]
        try:
            adapter = mt3_infer.load_model("yourmt3", checkpoint_path=str(ckpt), device=device, auto_download=False)
        finally:
            torch.load = orig_load  # type: ignore[assignment]

    if adapter_cache is not None:
        _save_yourmt3_bf16_adapter_cache(adapter, adapter_cache)
    return adapter


def preload_yourmt3_cpu(job_dir: Path) -> Any:
    """Load direct BF16 YourMT3+ adapter on CPU (~0.07s cached) so loading overlaps beat_this."""
    ckpt = find_yourmt3_ckpt(job_dir)
    if ckpt is None:
        return None
    try:
        import mt3_infer
        import torch

        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        adapter_cache = _fast_cache_file(ckpt, "bf16_adapter_v2") if use_bf16 else None
        if adapter_cache is not None and adapter_cache.is_file():
            try:
                return torch.load(adapter_cache, map_location="cpu", weights_only=False)
            except Exception:
                adapter_cache.unlink(missing_ok=True)

        cache_pt = _fast_cache_file(ckpt, "stripped_bf16_v1") if use_bf16 else None
        target = cache_pt if (cache_pt is not None and cache_pt.is_file()) else ckpt

        orig_load = torch.load

        def _mmap_load(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("mmap", True)
            try:
                return orig_load(*args, **kwargs)
            except Exception:
                kwargs.pop("mmap", None)
                return orig_load(*args, **kwargs)

        torch.load = _mmap_load  # type: ignore[assignment]
        try:
            ad = mt3_infer.load_model("yourmt3", checkpoint_path=str(target), device="cpu", auto_download=False)
        finally:
            torch.load = orig_load  # type: ignore[assignment]
        if adapter_cache is not None:
            _save_yourmt3_bf16_adapter_cache(ad, adapter_cache)
        return ad
    except Exception:
        return None


def _envelope_100hz(path: Path) -> tuple[np.ndarray, float]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    hop = max(1, round(sr / 100))
    energy = np.einsum("ij,ij->i", data, data) / max(1, data.shape[1])
    samples = len(energy) // hop * hop
    env = np.sqrt(energy[:samples].reshape(-1, hop).mean(axis=1)) if samples else np.array([0.0], dtype=np.float32)
    p95 = float(np.percentile(env, 95)) if len(env) else 1e-6
    return env.astype(np.float32), max(p95, 1e-6)


def _note_rms(env: np.ndarray, p95: float, start: float, end: float) -> float:
    if not len(env):
        return 0.5
    lo = max(0, min(len(env) - 1, int(round(start * 100))))
    hi = max(lo + 1, min(len(env), int(round(end * 100))))
    val = float(np.mean(env[lo:hi])) / p95
    return round(float(min(1.0, max(0.0, val))), 3)


def _gm_to_other_family(program: int) -> str | None:
    if 40 <= program <= 51:
        return "strings"
    if 16 <= program <= 23 or 8 <= program <= 15:
        return "keys"
    if 80 <= program <= 95:
        return "synth"
    if 56 <= program <= 63:
        return "brass"
    if 64 <= program <= 79:
        return "winds"
    if 0 <= program <= 7:
        return "piano"
    if 24 <= program <= 31:
        return "guitar"
    return None


def _clean_instrument_notes(raw: list[dict[str, Any]], *, min_dur: float = 0.075, merge_gap: float = 0.055) -> list[dict[str, Any]]:
    if not raw:
        return []
    by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for note in raw:
        if note["endTime"] - note["startTime"] < min_dur:
            continue
        if note["energy"] < 0.12:
            continue
        by_key.setdefault((note["instrument"], int(note["midi"])), []).append(dict(note))

    cleaned: list[dict[str, Any]] = []
    for segs in by_key.values():
        segs.sort(key=lambda item: item["startTime"])
        merged: list[dict[str, Any]] = []
        for seg in segs:
            if merged and seg["startTime"] <= merged[-1]["endTime"] + merge_gap:
                prev = merged[-1]
                prev["endTime"] = round(max(prev["endTime"], seg["endTime"]), 3)
                prev["energy"] = round(max(prev["energy"], seg["energy"]), 3)
            else:
                merged.append(seg)
        cleaned.extend(merged)
    cleaned.sort(key=lambda item: (item["startTime"], -item["energy"], item["midi"]))
    return cleaned


def _fast_yourmt3_decode_batch(
    ymt3: Any,
    audio_batch: Any,
    *,
    max_length: int = 80,
    eos_check_interval: int = 4,
) -> np.ndarray:
    """Cached autoregressive decode with exact stream-level compaction for finished channels."""
    import torch

    spec = ymt3.spectrogram(audio_batch)
    enc_in = ymt3.pre_encoder(spec)
    enc_hs = ymt3.encoder(inputs_embeds=enc_in)["last_hidden_state"]
    enc_hs = ymt3.pre_decoder(enc_hs)

    bsz = enc_hs.shape[0]
    device = enc_hs.device
    decoder_type = ymt3.decoder_type
    eos_id = 1
    pad_id = 0

    # MultiChannelT5Decoder flattens (B, K, T, D) -> (B*K, T, D) where all B*K streams
    # decode independently. Pruning silent/finished streams right after step 0 (and every
    # 4 steps thereafter) cuts compute 3-5x with bit-identical token outputs.
    if decoder_type != "t5" and hasattr(ymt3.decoder, "decoder") and enc_hs.dim() == 4:
        num_ch = ymt3.decoder.num_channels
        total_streams = bsz * num_ch
        flat_enc = enc_hs.reshape(total_streams, enc_hs.shape[2], enc_hs.shape[3])
        active_idx = torch.arange(total_streams, device=device, dtype=torch.long)
        dec_input_ids = torch.zeros((total_streams, 1), dtype=torch.long, device=device)
        alive = torch.ones(total_streams, dtype=torch.bool, device=device)
        out_buf = torch.zeros((total_streams, max_length), dtype=torch.long, device=device)
        past_key_values = None
        t5_stack = ymt3.decoder.decoder

        for step in range(max_length):
            dec_out = t5_stack(
                inputs_embeds=ymt3.embed_tokens(dec_input_ids),
                encoder_hidden_states=flat_enc,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
            past_key_values = dec_out["past_key_values"]
            next_ids = ymt3.lm_head(dec_out["last_hidden_state"]).argmax(-1)
            toks = torch.where(alive, next_ids[:, 0], pad_id)
            out_buf[active_idx, step] = toks
            alive = alive & toks.ne(eos_id)
            dec_input_ids = next_ids
            if step == 0 or ((step & (eos_check_interval - 1)) == (eos_check_interval - 1)):
                n_alive = int(alive.sum().item())
                if n_alive == 0:
                    break
                if n_alive < active_idx.numel():
                    keep = alive
                    active_idx = active_idx[keep]
                    dec_input_ids = dec_input_ids[keep]
                    flat_enc = flat_enc[keep]
                    past_key_values = tuple(tuple(t[keep] for t in layer_kv) for layer_kv in past_key_values)
                    alive = torch.ones(n_alive, dtype=torch.bool, device=device)

        return out_buf.reshape(bsz, num_ch, max_length).detach().cpu().numpy()

    dec_input_shape = (bsz, 1) if decoder_type == "t5" else (bsz, ymt3.decoder.num_channels, 1)
    dec_input_ids = torch.zeros(dec_input_shape, dtype=torch.long, device=device)
    dec_hs, past_key_values = ymt3.decoder(
        inputs_embeds=ymt3.embed_tokens(dec_input_ids),
        encoder_hidden_states=enc_hs,
        return_dict=False,
    )
    pred_ids = ymt3.lm_head(dec_hs).argmax(-1)
    unfinished = torch.ones(dec_input_shape, dtype=torch.bool, device=device)
    dec_input_ids = pred_ids[:, -1:].contiguous() if decoder_type == "t5" else pred_ids[:, :, -1:].contiguous()
    chunks = [pred_ids]

    for step in range(max_length - 1):
        dec_hs, past_key_values = ymt3.decoder(
            inputs_embeds=ymt3.embed_tokens(dec_input_ids),
            encoder_hidden_states=enc_hs,
            past_key_values=past_key_values,
            return_dict=False,
        )
        next_ids = ymt3.lm_head(dec_hs).argmax(-1)
        dec_input_ids = next_ids
        masked = torch.where(unfinished, next_ids, pad_id)
        chunks.append(masked)
        unfinished = unfinished & masked.ne(eos_id)
        if (step & (eos_check_interval - 1)) == (eos_check_interval - 1) and not bool(unfinished.any()):
            break

    full = torch.cat(chunks, dim=-1)
    if full.dim() == 2:
        full = full.unsqueeze(1)
    return full.detach().cpu().numpy()


def _mido_to_events(midi_file: Any) -> list[tuple[int, bool, float, float, int]]:
    """Extract note events directly from mido.MidiFile without pretty_midi round-trip (~13x faster)."""
    import bisect

    tpb = int(getattr(midi_file, "ticks_per_beat", 480) or 480)
    tempos: list[tuple[int, int]] = [(0, 500000)]
    for tr in midi_file.tracks:
        tk = 0
        for msg in tr:
            tk += int(msg.time)
            if msg.type == "set_tempo":
                tempos.append((tk, int(msg.tempo)))
    tempos.sort(key=lambda x: x[0])
    tmap: list[tuple[int, int]] = []
    for tk, tp in tempos:
        if tmap and tmap[-1][0] == tk:
            tmap[-1] = (tk, tp)
        else:
            tmap.append((tk, tp))
    cum_s: list[float] = [0.0]
    for idx in range(1, len(tmap)):
        dt = tmap[idx][0] - tmap[idx - 1][0]
        cum_s.append(cum_s[-1] + dt * (tmap[idx - 1][1] / 1_000_000.0) / tpb)
    t_ticks = [x[0] for x in tmap]

    def _tick_to_sec(tick: int) -> float:
        i = bisect.bisect_right(t_ticks, tick) - 1
        if i < 0:
            i = 0
        return cum_s[i] + (tick - t_ticks[i]) * (tmap[i][1] / 1_000_000.0) / tpb

    events: list[tuple[int, bool, float, float, int]] = []
    for tr in midi_file.tracks:
        tk = 0
        prog: dict[int, int] = {}
        active: dict[tuple[int, int], int] = {}
        for msg in tr:
            tk += int(msg.time)
            mtype = msg.type
            if mtype == "program_change":
                prog[int(msg.channel)] = int(msg.program)
            elif mtype == "note_on" and int(msg.velocity) > 0:
                ch = int(msg.channel)
                pitch = int(msg.note)
                key = (ch, pitch)
                if key in active:
                    s0 = _tick_to_sec(active.pop(key))
                    s1 = _tick_to_sec(tk)
                    if s1 > s0:
                        events.append((0 if ch == 9 else prog.get(ch, 0), ch == 9, s0, s1, pitch))
                active[key] = tk
            elif mtype == "note_off" or (mtype == "note_on" and int(msg.velocity) == 0):
                ch = int(msg.channel)
                pitch = int(msg.note)
                key = (ch, pitch)
                if key in active:
                    s0 = _tick_to_sec(active.pop(key))
                    s1 = _tick_to_sec(tk)
                    if s1 > s0:
                        events.append((0 if ch == 9 else prog.get(ch, 0), ch == 9, s0, s1, pitch))
    return events


def _transcribe_audio_yourmt3_fast(
    adapter: Any,
    audio_mono_16k: np.ndarray,
    *,
    bsz: int = 24,
    max_tokens: int = 64,
    max_dec_streams: int = 1024,
) -> list[tuple[int, bool, float, float, int]]:
    """Run 1-pass globally stream-compacted BF16/FP16 YourMT3+ transcription."""
    import torch

    peak = float(np.max(np.abs(audio_mono_16k))) if len(audio_mono_16k) else 0.0
    if peak <= 1e-5:
        return []
    y = (audio_mono_16k / peak) if peak > 1.0 else audio_mono_16k
    segs = adapter.preprocess(y, 16000)
    if segs.shape[0] == 0:
        return []

    rms = torch.sqrt((segs ** 2).mean(dim=(1, 2)))
    active_idx = torch.nonzero(rms > 0.004, as_tuple=False).squeeze(1)
    if active_idx.numel() == 0:
        return []

    ymt3 = adapter.model
    device = torch.device(adapter.device_str)
    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if use_bf16:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        if not getattr(ymt3, "_fast_moe_patched", False):
            for attr in ("pre_encoder", "encoder", "pre_decoder", "decoder", "lm_head", "embed_tokens"):
                sub = getattr(ymt3, attr, None)
                if sub is not None:
                    sub.to(dtype=torch.bfloat16)
    if use_amp:
        _patch_yourmt3_fast_moe(ymt3, device, amp_dtype)
    if bsz <= 0:
        vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device.type == "cuda" else 0.0
        bsz = 24 if vram_gb >= 6.0 else 16
    env_max = os.environ.get("MUSICSCOPE_YOURMT3_MAX_TOKENS")
    cap_tokens = int(env_max) if env_max else max_tokens

    # Global 2-phase compaction for MultiChannelT5Decoder:
    # Phase 1 runs the encoder + decoder steps 0..1 per mini-batch to discard ~76% silent
    # instrument channels immediately. Phase 2 decodes all surviving streams across the entire
    # song in one compact batched loop, cutting Python/kernel launch overhead by ~7x.
    can_global = (
        device.type == "cuda"
        and getattr(ymt3, "decoder_type", "") != "t5"
        and hasattr(ymt3.decoder, "decoder")
        and cap_tokens >= 4
    )
    full: np.ndarray | None = None
    if can_global:
        num_ch = ymt3.decoder.num_channels
        t5_stack = ymt3.decoder.decoder
        eos_id = 1
        pad_id = 0
        active_segs = segs[active_idx]
        n_act = active_idx.numel()
        full_out = torch.zeros((segs.shape[0], num_ch, cap_tokens), dtype=torch.long, device=device)
        surv_seg_ids: list[Any] = []
        surv_ch_ids: list[Any] = []
        surv_next_ids: list[Any] = []
        surv_enc: list[Any] = []
        surv_pkv_layers: list[list[list[Any]]] | None = None

        cur_bsz = bsz
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype):
            i = 0
            while i < n_act:
                batch = active_segs[i : i + cur_bsz].to(device, non_blocking=True)
                b_orig = active_idx[i : i + cur_bsz].to(device, non_blocking=True)
                b_len = batch.shape[0]
                try:
                    spec = ymt3.spectrogram(batch)
                    enc_in = ymt3.pre_encoder(spec)
                    enc_hs = ymt3.encoder(inputs_embeds=enc_in)["last_hidden_state"]
                    enc_hs = ymt3.pre_decoder(enc_hs)
                    if enc_hs.dim() != 4:
                        can_global = False
                        break
                    total_s = b_len * num_ch
                    flat_enc = enc_hs.reshape(total_s, enc_hs.shape[2], enc_hs.shape[3])
                    seg_map = b_orig.unsqueeze(1).expand(b_len, num_ch).reshape(total_s)
                    ch_map = (
                        torch.arange(num_ch, device=device, dtype=torch.long)
                        .unsqueeze(0)
                        .expand(b_len, num_ch)
                        .reshape(total_s)
                    )

                    ids0 = torch.zeros((total_s, 1), dtype=torch.long, device=device)
                    d0 = t5_stack(
                        inputs_embeds=ymt3.embed_tokens(ids0),
                        encoder_hidden_states=flat_enc,
                        use_cache=True,
                        return_dict=True,
                    )
                    pkv = d0["past_key_values"]
                    tok0 = ymt3.lm_head(d0["last_hidden_state"]).argmax(-1)
                    full_out[seg_map, ch_map, 0] = tok0[:, 0]
                    alive = tok0[:, 0].ne(eos_id)

                    d1 = t5_stack(
                        inputs_embeds=ymt3.embed_tokens(tok0),
                        encoder_hidden_states=flat_enc,
                        past_key_values=pkv,
                        use_cache=True,
                        return_dict=True,
                    )
                    pkv = d1["past_key_values"]
                    tok1 = ymt3.lm_head(d1["last_hidden_state"]).argmax(-1)
                    t1_masked = torch.where(alive, tok1[:, 0], pad_id)
                    full_out[seg_map, ch_map, 1] = t1_masked
                    alive = alive & t1_masked.ne(eos_id)

                    keep = alive
                    if bool(keep.any()):
                        surv_seg_ids.append(seg_map[keep])
                        surv_ch_ids.append(ch_map[keep])
                        surv_next_ids.append(tok1[keep])
                        surv_enc.append(flat_enc[keep])
                        if surv_pkv_layers is None:
                            surv_pkv_layers = [[[] for _ in range(len(layer_kv))] for layer_kv in pkv]
                        for li, layer_kv in enumerate(pkv):
                            for ti, tensor in enumerate(layer_kv):
                                surv_pkv_layers[li][ti].append(tensor[keep])
                    del batch, spec, enc_in, enc_hs, flat_enc, d0, d1, pkv
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if cur_bsz > 4:
                        cur_bsz = max(4, cur_bsz // 2)
                        continue
                    can_global = False
                    break
                i += b_len

            if can_global and surv_seg_ids and surv_pkv_layers is not None:
                all_seg = torch.cat(surv_seg_ids, dim=0)
                all_ch = torch.cat(surv_ch_ids, dim=0)
                all_ids = torch.cat(surv_next_ids, dim=0)
                all_enc = torch.cat(surv_enc, dim=0)
                all_pkv = tuple(tuple(torch.cat(ts, dim=0) for ts in layer_ts) for layer_ts in surv_pkv_layers)
                del surv_seg_ids, surv_ch_ids, surv_next_ids, surv_enc, surv_pkv_layers

                n_surv = all_seg.shape[0]
                g0 = 0
                cur_streams = max_dec_streams
                while g0 < n_surv:
                    g1 = min(n_surv, g0 + cur_streams)
                    c_seg = all_seg[g0:g1]
                    c_ch = all_ch[g0:g1]
                    c_ids = all_ids[g0:g1]
                    c_enc = all_enc[g0:g1]
                    c_pkv = tuple(tuple(t[g0:g1] for t in layer_kv) for layer_kv in all_pkv)
                    c_alive = torch.ones(g1 - g0, dtype=torch.bool, device=device)
                    try:
                        for step in range(2, cap_tokens):
                            dout = t5_stack(
                                inputs_embeds=ymt3.embed_tokens(c_ids),
                                encoder_hidden_states=c_enc,
                                past_key_values=c_pkv,
                                use_cache=True,
                                return_dict=True,
                            )
                            c_pkv = dout["past_key_values"]
                            next_ids = ymt3.lm_head(dout["last_hidden_state"]).argmax(-1)
                            toks = torch.where(c_alive, next_ids[:, 0], pad_id)
                            full_out[c_seg, c_ch, step] = toks
                            c_alive = c_alive & toks.ne(eos_id)
                            c_ids = next_ids
                            if (step & 3) == 3:
                                n_al = int(c_alive.sum().item())
                                if n_al == 0:
                                    break
                                if n_al < c_seg.numel():
                                    k = c_alive
                                    c_seg = c_seg[k]
                                    c_ch = c_ch[k]
                                    c_ids = c_ids[k]
                                    c_enc = c_enc[k]
                                    c_pkv = tuple(tuple(t[k] for t in layer_kv) for layer_kv in c_pkv)
                                    c_alive = torch.ones(n_al, dtype=torch.bool, device=device)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if cur_streams > 128:
                            cur_streams = max(128, cur_streams // 2)
                            continue
                        raise
                    g0 = g1
                full = full_out.cpu().numpy()
            elif can_global:
                full = full_out.cpu().numpy()

    if full is None:
        # Fallback path for CPU or single-channel models.
        order = torch.argsort(rms[active_idx])
        sorted_idx = active_idx[order]
        sorted_segs = segs[sorted_idx]
        preds_list: list[np.ndarray] = []
        cur_bsz = bsz if device.type == "cuda" else min(4, bsz)
        with torch.inference_mode():
            i = 0
            n = sorted_segs.shape[0]
            while i < n:
                batch = sorted_segs[i : i + cur_bsz].to(device, non_blocking=True)
                try:
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            out = _fast_yourmt3_decode_batch(ymt3, batch, max_length=cap_tokens)
                    else:
                        out = _fast_yourmt3_decode_batch(ymt3, batch, max_length=cap_tokens)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if cur_bsz > 4:
                        cur_bsz = max(4, cur_bsz // 2)
                        continue
                    raise
                for row in out:
                    preds_list.append(row)
                i += len(batch)
        if not preds_list:
            return []
        max_len = max(p.shape[-1] for p in preds_list)
        n_ch = preds_list[0].shape[0]
        full = np.zeros((segs.shape[0], n_ch, max_len), dtype=preds_list[0].dtype)
        for k, orig_i in enumerate(sorted_idx.tolist()):
            p = preds_list[k]
            full[orig_i, :, : p.shape[-1]] = p

    midi = adapter.decode([full])
    return _mido_to_events(midi)


def select_active_harmony_stems(stems: dict[str, Any]) -> list[str]:
    """Select active harmony stems while gating low-level separator bleed in 'other' on dominant guitar/piano tracks."""
    piano_active = bool(stems.get("piano", {}).get("active"))
    guitar_active = bool(stems.get("guitar", {}).get("active"))
    other_active = bool(stems.get("other", {}).get("active"))
    piano_rel = float(stems.get("piano", {}).get("relRms", 0.0))
    guitar_rel = float(stems.get("guitar", {}).get("relRms", 0.0))
    other_rel = float(stems.get("other", {}).get("relRms", 0.0))
    if other_active and max(piano_rel, guitar_rel) >= 0.35 and other_rel < 0.12:
        other_active = False
    active = [
        name for name, flag in (("piano", piano_active), ("guitar", guitar_active), ("other", other_active)) if flag
    ]
    return active or ["other"]


def ensure_multi_instrument_analysis(
    job_dir: Path,
    *,
    allow_compute: bool = True,
    preloaded_stems: dict[str, np.ndarray] | None = None,
    preloaded_manifest: dict[str, Any] | None = None,
    preloaded_model: Any = None,
    preloaded_envelopes: dict[str, tuple[np.ndarray, float]] | None = None,
    preloaded_y16: np.ndarray | None = None,
    sample_rate: int = 44100,
    cached_model: Any = None,
    return_model_box: list[Any] | None = None,
    write_cache: bool = True,
) -> dict[str, Any] | None:
    """Return cached 6-stem + YourMT3+ multi-instrument analysis, computing once when allowed."""
    master = _master_audio_path(job_dir)
    if master is None:
        return None
    cache_path = job_dir / "stage_instruments.json"
    stamp = _file_stamp(master)
    stems_dir = job_dir / "stems_6s"

    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and cached.get("version") == CACHE_VERSION
                and cached.get("stamp") == stamp
                and isinstance(cached.get("notes"), list)
                and isinstance(cached.get("instruments"), list)
                and all((stems_dir / f"{s}.wav").is_file() for s in ROFORMER_STEMS)
            ):
                return cached
        except (OSError, ValueError):
            pass

    if not allow_compute:
        return None

    manifest = preloaded_manifest if preloaded_manifest is not None else ensure_roformer_stems(job_dir, allow_compute=True)
    if manifest is None:
        return None
    ckpt = find_yourmt3_ckpt(job_dir)
    if ckpt is None and preloaded_model is None:
        return None

    try:
        import mt3_infer
        import torch
    except ImportError:
        return None

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    stems = manifest["stems"]
    vocals_active = bool(stems.get("vocals", {}).get("active"))
    active_harm_stems = select_active_harmony_stems(stems)
    piano_active = "piano" in active_harm_stems
    guitar_active = "guitar" in active_harm_stems
    other_active = "other" in active_harm_stems

    stem_envs: dict[str, tuple[np.ndarray, float]] = {}
    if preloaded_envelopes:
        stem_envs.update(preloaded_envelopes)

    load_targets = list(active_harm_stems) + (["vocals"] if vocals_active else [])
    need_mix = preloaded_y16 is None
    need_load = [s for s in load_targets if (s not in stem_envs) or (need_mix and s in active_harm_stems)]

    harm_mix: np.ndarray | None = None
    harm_sr = int(manifest.get("sampleRate") or sample_rate)
    if need_load:
        def _load_mono_and_env(stem_name: str) -> tuple[str, np.ndarray | None, int, np.ndarray, float]:
            if preloaded_stems is not None and stem_name in preloaded_stems:
                data = preloaded_stems[stem_name]
                sr = int(manifest.get("sampleRate") or sample_rate)
                if data.ndim == 1:
                    data = data[:, None]
            else:
                data, sr = sf.read(stems_dir / f"{stem_name}.wav", dtype="float32", always_2d=True)
            if stem_name in stem_envs:
                env, p95 = stem_envs[stem_name]
            else:
                hop = max(1, round(sr / 100))
                energy = np.einsum("ij,ij->i", data, data) / max(1, data.shape[1])
                samples = len(energy) // hop * hop
                env = np.sqrt(energy[:samples].reshape(-1, hop).mean(axis=1)) if samples else np.array([0.0], dtype=np.float32)
                p95 = max(float(np.percentile(env, 95)) if len(env) else 1e-6, 1e-6)
                env = env.astype(np.float32)
            mono = data.mean(axis=1) if (need_mix and stem_name in active_harm_stems) else None
            return stem_name, mono, sr, env, p95

        with ThreadPoolExecutor(max_workers=min(3, len(need_load))) as io_pool:
            for s_name, mono, sr, env, p95 in io_pool.map(_load_mono_and_env, need_load):
                stem_envs[s_name] = (env, p95)
                if mono is not None:
                    harm_sr = sr
                    harm_mix = mono.copy() if harm_mix is None else (harm_mix + mono[: len(harm_mix)])

    vocal_env, vocal_p95 = stem_envs.get("vocals", (np.zeros(0, dtype=np.float32), 1.0))
    vocal_rel = float(stems.get("vocals", {}).get("relRms", 0.0))
    if preloaded_y16 is not None:
        y16 = preloaded_y16
    elif harm_mix is not None and len(harm_mix):
        if harm_sr == 16000:
            y16 = harm_mix.astype(np.float32, copy=False)
        else:
            from scipy.signal import resample_poly
            g = math.gcd(int(harm_sr), 16000)
            y16 = resample_poly(harm_mix, 16000 // g, int(harm_sr) // g).astype(np.float32, copy=False)
    else:
        y16 = np.zeros(0, dtype=np.float32)

    if cached_model is not None:
        model = cached_model
        if getattr(model, "device_str", "cpu") != device:
            model.model.to(device)
            model.device_str = device
    elif preloaded_model is not None:
        model = preloaded_model
        if getattr(model, "device_str", "cpu") != device:
            if device == "cuda" and torch.cuda.is_bf16_supported() and not getattr(model.model, "_fast_moe_patched", False):
                # Convert heavy transformer submodules to BF16 on CPU first to halve PCIe transfer time.
                for attr in ("pre_encoder", "encoder", "pre_decoder", "decoder", "lm_head", "embed_tokens"):
                    sub = getattr(model.model, attr, None)
                    if sub is not None:
                        sub.to(dtype=torch.bfloat16)
            model.model.to(device)
            model.device_str = device
    else:
        assert ckpt is not None
        model = _load_yourmt3_fast(ckpt, device=device)
    token_cap = 52 if len(active_harm_stems) == 1 else 64
    events = [e for e in _transcribe_audio_yourmt3_fast(model, y16, bsz=0, max_tokens=token_cap, max_dec_streams=1024) if not e[1]]

    if return_model_box is not None:
        return_model_box.append(model)
    else:
        del model
        gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    raw_notes: list[dict[str, Any]] = []
    instrument_audio_stem: dict[str, str] = {}
    bucket: dict[str, list[dict[str, Any]]] = {}

    for prog, _, start, end, pitch in events:
        if end - start < 0.075 or not (28 <= pitch <= 103):
            continue
        fam = _gm_to_other_family(prog)
        if fam is None:
            continue
        if fam == "piano" and (4 <= prog <= 7):
            fam = "keys"
        if fam in ("piano", "keys") and piano_active:
            stem_key = "piano"
        elif fam == "guitar" and guitar_active:
            stem_key = "guitar"
        elif other_active:
            stem_key = "other"
        else:
            stem_key = active_harm_stems[0]

        env, p95 = stem_envs.get(stem_key, (np.zeros(0, dtype=np.float32), 1.0))
        note_e = _note_rms(env, p95, start, end)
        if note_e < 0.13:
            continue
        # Suppress residual vocal bleed misclassified as reed/winds when vocals dominate.
        if fam == "winds" and vocals_active and len(vocal_env):
            v_e = _note_rms(vocal_env, vocal_p95, start, end) * vocal_rel
            s_e = note_e * float(stems.get(stem_key, {}).get("relRms", 0.0))
            if v_e > s_e * 2.2:
                continue
        bucket.setdefault(fam, []).append({
            "instrument": fam,
            "audioStem": stem_key,
            "startTime": round(start, 3),
            "endTime": round(end, 3),
            "midi": int(pitch),
            "energy": note_e,
        })

    # Split orchestral strings into Violin (high/mid) and Cello (low) when both registers carry the piece.
    strings_list = bucket.pop("strings", [])
    if strings_list:
        low_str = [n for n in strings_list if n["midi"] < 55]
        high_str = [n for n in strings_list if n["midi"] >= 55]
        if len(low_str) >= max(8, int(0.12 * len(strings_list))) and len(high_str) >= max(12, int(0.25 * len(strings_list))):
            for n in high_str:
                n["instrument"] = "violin"
            for n in low_str:
                n["instrument"] = "cello"
            bucket["violin"] = high_str
            bucket["cello"] = low_str
        elif len(low_str) > len(high_str):
            for n in strings_list:
                n["instrument"] = "cello"
            bucket["cello"] = strings_list
        else:
            bucket["strings"] = strings_list

    for fam, items in bucket.items():
        if len(items) < 8:
            continue
        instrument_audio_stem[fam] = Counter(n["audioStem"] for n in items).most_common(1)[0][0]
        raw_notes.extend(items)

    notes = _clean_instrument_notes(raw_notes)
    counts = Counter(n["instrument"] for n in notes)
    total_detected = sum(counts.values())
    min_count = max(8, int(total_detected * 0.025))
    instruments: list[dict[str, Any]] = []
    for inst_id, count in counts.most_common():
        if count < min_count:
            continue
        stem_key = instrument_audio_stem.get(inst_id, "other")
        instruments.append({
            "id": inst_id,
            "label": INSTRUMENT_LABELS.get(inst_id, inst_id.title()),
            "audioStem": stem_key,
            "relRms": float(stems.get(stem_key, {}).get("relRms", 0.0)),
            "noteCount": int(count),
        })

    kept_ids = {item["id"] for item in instruments}
    notes = [n for n in notes if n["instrument"] in kept_ids]

    payload = {
        "version": CACHE_VERSION,
        "separator": manifest.get("separator", "bs_roformer_sw"),
        "transcriber": "yourmt3_moe_multi",
        "stamp": stamp,
        "duration": manifest["duration"],
        "stems": stems,
        "instruments": instruments,
        "notes": notes,
        "elapsedSeconds": round(time.perf_counter() - t0, 2),
    }
    if write_cache:
        _atomic_write_json(cache_path, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-compute BS-RoFormer-SW 6-stem + YourMT3+ multi-instrument cache.")
    parser.add_argument("--job-dir", required=True, type=Path, help="MusicScope job directory.")
    args = parser.parse_args()
    result = ensure_multi_instrument_analysis(args.job_dir, allow_compute=True)
    if result is None:
        raise SystemExit("Unable to compute multi-instrument analysis (check models and original audio).")
    summary = {k: v for k, v in result.items() if k != "notes"}
    summary["totalNotes"] = len(result["notes"])
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
