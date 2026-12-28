"""Native Numba AVX2 Direct-NV12 Stage Compositor + PyAV NVENC MP4 Renderer."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any

import av
import numba as nb
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

if __package__:
    from .stage_node_bridge import NodeSceneSession, has_nvenc_pyav, start_gpu_prewarm
else:
    from stage_node_bridge import NodeSceneSession, has_nvenc_pyav, start_gpu_prewarm

TAU = math.tau
CHORUS_SPEED = 2.0 / 1.4
STAGE_LANE_KEYS = ("vocals", "harmony", "bass", "drums")
VOICES = ("vocals", "harmony", "bass")
BLACK_KEY_MODS = frozenset((1, 3, 6, 8, 10))
PAPER_HEX = "#FFF5E6"
CORAL_HEX = "#F06449"
LIGHT_CORAL_HEX = "#FFB39F"

EXPANDED_INSTRUMENT_COLORS: dict[str, str] = {
    "piano": "#F6D294",
    "keys": "#EAC489",
    "violin": "#EE937C",
    "strings": "#EE937C",
    "cello": "#8AC0DE",
    "bass": "#9BC9E8",
    "guitar": "#E8A074",
    "synth": "#ABB8E8",
    "brass": "#E5B86B",
    "winds": "#8ECBB9",
    "vocals": "#F7D69B",
    "harmony": "#F6D294",
}

NVENC_QP: dict[str, str] = {
    "high": "21",
    "balanced": "27",
    "lite": "30",
}


def _clamp(v: float, lo: float, hi: float) -> float:
    if not math.isfinite(v):
        return lo
    return lo if v < lo else (hi if v > hi else v)


def _smooth(x: float) -> float:
    k = 1.0 if x >= 1.0 else (0.0 if x <= 0.0 else x)
    return k * k * (3.0 - 2.0 * k)


def _pseudo_random(seed: float) -> float:
    x = math.sin(seed * 12.9898 + 78.233) * 43758.5453
    return x - math.floor(x)


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    s = h.lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    try:
        n = int(s, 16)
        return (n >> 16) & 255, (n >> 8) & 255, n & 255
    except ValueError:
        return 255, 255, 255


def _tint_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = _clamp(t, 0.0, 1.0)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def _rgb_to_yuv_bt601(r: int, g: int, b: int) -> tuple[int, int, int]:
    # BT.601 full-range matches standard RGB->NV12 conversion cleanly.
    y = int(_clamp(round(0.299 * r + 0.587 * g + 0.114 * b), 0, 255))
    u = int(_clamp(round(-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0), 0, 255))
    v = int(_clamp(round(0.5 * r - 0.418688 * g - 0.081312 * b + 128.0), 0, 255))
    return y, u, v


def _hex_to_yuv(h: str) -> tuple[int, int, int]:
    return _rgb_to_yuv_bt601(*_hex_to_rgb(h))


def _rgb_array_to_nv12(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert HxWx3 uint8 RGB array to NV12 (Y: HxW, UV: (H//2)xW)."""
    rf = rgb.astype(np.float32)
    r, g, b = rf[:, :, 0], rf[:, :, 1], rf[:, :, 2]
    y = np.clip(0.299 * r + 0.587 * g + 0.114 * b + 0.5, 0, 255).astype(np.uint8)
    r2 = 0.25 * (r[0::2, 0::2] + r[0::2, 1::2] + r[1::2, 0::2] + r[1::2, 1::2])
    g2 = 0.25 * (g[0::2, 0::2] + g[0::2, 1::2] + g[1::2, 0::2] + g[1::2, 1::2])
    b2 = 0.25 * (b[0::2, 0::2] + b[0::2, 1::2] + b[1::2, 0::2] + b[1::2, 1::2])
    u = np.clip(-0.168736 * r2 - 0.331264 * g2 + 0.5 * b2 + 128.5, 0, 255).astype(np.uint8)
    v = np.clip(0.5 * r2 - 0.418688 * g2 - 0.081312 * b2 + 128.5, 0, 255).astype(np.uint8)
    h2, w2 = u.shape
    uv = np.empty((h2, w2 * 2), dtype=np.uint8)
    uv[:, 0::2] = u
    uv[:, 1::2] = v
    return y, uv


def _rgba_img_to_yuva(img: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert RGBA PIL image to 4 uint8 planes (Y, U, V, A) for fast Numba sprite blitting."""
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    rf = arr[:, :, 0].astype(np.float32)
    gf = arr[:, :, 1].astype(np.float32)
    bf = arr[:, :, 2].astype(np.float32)
    y = np.clip(0.299 * rf + 0.587 * gf + 0.114 * bf + 0.5, 0, 255).astype(np.uint8)
    u = np.clip(-0.168736 * rf - 0.331264 * gf + 0.5 * bf + 128.5, 0, 255).astype(np.uint8)
    v = np.clip(0.5 * rf - 0.418688 * gf - 0.081312 * bf + 128.5, 0, 255).astype(np.uint8)
    a = np.ascontiguousarray(arr[:, :, 3])
    return np.ascontiguousarray(y), np.ascontiguousarray(u), np.ascontiguousarray(v), a


# ---------------------------------------------------------------------------
# Font discovery & Pillow 2x AA static chrome / icons / vinyl / text sprites
# ---------------------------------------------------------------------------

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _find_font_file(kind: str) -> str | None:
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if kind == "serif":
        cands = ["georgia.ttf", "times.ttf", "cambria.ttc"]
    elif kind == "serif_italic":
        cands = ["georgiai.ttf", "timesi.ttf", "georgia.ttf"]
    elif kind == "sans_bold":
        cands = ["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf", "segoeui.ttf"]
    elif kind == "sans":
        cands = ["segoeui.ttf", "arial.ttf"]
    elif kind == "cjk":
        cands = ["msyhbd.ttc", "msyh.ttc", "NotoSansSC-VF.ttf", "YuGothB.ttc", "meiryob.ttc", "msgothic.ttc"]
    else:
        cands = ["segoeui.ttf"]
    for name in cands:
        p = win_fonts / name
        if p.is_file():
            return str(p)
    return None


def _get_font(kind: str, px: float) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(8, int(round(px)))
    key = (kind, size)
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached
    fp = _find_font_file(kind)
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    if fp:
        try:
            font = ImageFont.truetype(fp, size=size)
        except OSError:
            font = ImageFont.load_default()
    else:
        font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _has_cjk(text: str) -> bool:
    for ch in text:
        o = ord(ch)
        if o >= 0x2E80:
            return True
    return False


def _draw_radial_mist_pil(img: Image.Image, cx: float, cy: float, rx: float, ry: float, rgb: tuple[int, int, int], alpha: float) -> None:
    if alpha <= 0.005 or rx < 1 or ry < 1:
        return
    w, h = img.size
    x0 = max(0, int(math.floor(cx - rx)))
    y0 = max(0, int(math.floor(cy - ry)))
    x1 = min(w, int(math.ceil(cx + rx)))
    y1 = min(h, int(math.ceil(cy + ry)))
    if x1 <= x0 or y1 <= y0:
        return
    xs = (np.arange(x0, x1, dtype=np.float32) + 0.5 - cx) / max(1.0, rx)
    ys = (np.arange(y0, y1, dtype=np.float32) + 0.5 - cy) / max(1.0, ry)
    dist = np.sqrt(xs[None, :] ** 2 + ys[:, None] ** 2)
    # Match stageCanvasRenderer mist gradient: 0 -> 1.0, 0.38 -> 0.55, 1.0 -> 0.0
    a_norm = np.where(
        dist <= 0.38,
        1.0 - (dist / 0.38) * 0.45,
        np.clip((1.0 - dist) / 0.62, 0.0, 1.0) * 0.55,
    )
    a_u8 = np.clip(a_norm * alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    patch = np.empty((y1 - y0, x1 - x0, 4), dtype=np.uint8)
    patch[:, :, 0] = rgb[0]
    patch[:, :, 1] = rgb[1]
    patch[:, :, 2] = rgb[2]
    patch[:, :, 3] = a_u8
    img.alpha_composite(Image.fromarray(patch, mode="RGBA"), dest=(x0, y0))


def _cover_crop(im: Image.Image, tw: int, th: int) -> Image.Image:
    iw, ih = im.size
    if iw <= 0 or ih <= 0:
        return Image.new("RGB", (tw, th), (20, 18, 24))
    scale = max(tw / iw, th / ih)
    nw = max(tw, int(round(iw * scale)))
    nh = max(th, int(round(ih * scale)))
    resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
    left = (nw - tw) // 2
    top = (nh - th) // 2
    return resized.crop((left, top, left + tw, top + th))


def _room_exposure(art_lum: float, has_image: bool, has_vinyl: bool) -> dict[str, float]:
    lum = _clamp(art_lum, 0.0, 1.0)
    if not has_image:
        return {"scrimAlpha": 0.65, "vinylAlpha": 0.26, "labelDim": 0.0, "labelGain": 1.0}
    scrim = _clamp(0.50 + lum * 0.32, 0.52, 0.78) if has_vinyl else _clamp(0.42 + lum * 0.32, 0.44, 0.72)
    vinyl_a = _clamp(0.38 - lum * 0.18, 0.22, 0.38)
    label_dim = _clamp((lum - 0.32) * 0.40, 0.0, 0.26)
    label_gain = _clamp(1.10 - lum * 0.35, 1.0, 1.09)
    return {"scrimAlpha": scrim, "vinylAlpha": vinyl_a, "labelDim": label_dim, "labelGain": label_gain}


def _bake_instrument_icon_2x(label: str, size: int, rgb: tuple[int, int, int]) -> Image.Image:
    """Render crisp 2x supersampled vector instrument icon matching stageCanvasRenderer.ts."""
    sz = max(16, int(round(size)))
    s2 = sz * 2
    im = Image.new("RGBA", (s2, s2), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    cx = cy = s2 * 0.5
    s = s2 * 0.45
    col = (*rgb, 255)
    dark = (20, 17, 26, 255)
    lw = max(2, int(round(s2 * 0.085)))

    if label == "Vocals":
        dr.rounded_rectangle(
            (cx - s * 0.34, cy - s * 0.88, cx + s * 0.34, cy + s * 0.14),
            radius=s * 0.34, fill=col,
        )
        dr.arc((cx - s * 0.56, cy - s * 0.80, cx + s * 0.56, cy + s * 0.32), start=20, end=160, fill=col, width=lw)
        dr.line((cx, cy + s * 0.32, cx, cy + s * 0.78), fill=col, width=lw)
        dr.line((cx - s * 0.36, cy + s * 0.78, cx + s * 0.36, cy + s * 0.78), fill=col, width=lw)
    elif label == "Guitar":
        # Draw upright then rotate +41 deg (matching -0.23*pi canvas rotation)
        tmp = Image.new("RGBA", (s2, s2), (0, 0, 0, 0))
        td = ImageDraw.Draw(tmp)
        td.ellipse((cx - s * 0.78, cy - s * 0.31, cx + s * 0.18, cy + s * 0.65), fill=col)
        td.ellipse((cx - s * 0.21, cy - s * 0.29, cx + s * 0.45, cy + s * 0.37), fill=col)
        td.line((cx + s * 0.26, cy - s * 0.04, cx + s * 0.90, cy - s * 0.35), fill=col, width=max(3, int(round(s2 * 0.12))))
        td.ellipse((cx - s * 0.32, cy - s * 0.02, cx - s * 0.04, cy + s * 0.26), fill=dark)
        td.ellipse((cx + s * 0.78, cy - s * 0.50, cx + s * 1.04, cy - s * 0.22), fill=col)
        im = tmp.rotate(41, resample=Image.Resampling.BICUBIC)
    elif label in ("Piano", "Keys"):
        w = s * 1.62
        h = s * 1.24
        x0, y0 = cx - w / 2, cy - h / 2
        dr.rounded_rectangle((x0, y0, x0 + w, y0 + h), radius=s * 0.18, fill=col)
        kw = w / 3
        for idx in (1, 2):
            sx = x0 + kw * idx
            dr.rectangle((sx - s * 0.04, y0, sx + s * 0.04, y0 + h), fill=dark)
            dr.rounded_rectangle((sx - s * 0.17, y0, sx + s * 0.17, y0 + h * 0.58), radius=s * 0.06, fill=dark)
    elif label in ("Violin", "Strings"):
        tmp = Image.new("RGBA", (s2, s2), (0, 0, 0, 0))
        td = ImageDraw.Draw(tmp)
        td.ellipse((cx - s * 0.72, cy - s * 0.28, cx + s * 0.12, cy + s * 0.56), fill=col)
        td.ellipse((cx - s * 0.16, cy - s * 0.26, cx + s * 0.44, cy + s * 0.34), fill=col)
        td.line((cx + s * 0.28, cy - s * 0.02, cx + s * 0.86, cy - s * 0.26), fill=col, width=max(2, int(round(s2 * 0.10))))
        td.line((cx - s * 0.72, cy - s * 0.56, cx + s * 0.58, cy + s * 0.68), fill=col, width=max(2, int(round(s2 * 0.065))))
        td.line((cx - s * 0.18, cy + s * 0.02, cx - s * 0.14, cy + s * 0.26), fill=dark, width=max(2, int(round(s2 * 0.055))))
        im = tmp.rotate(40, resample=Image.Resampling.BICUBIC)
    elif label == "Cello":
        dr.ellipse((cx - s * 0.44, cy - s * 0.22, cx + s * 0.44, cy + s * 0.54), fill=col)
        dr.ellipse((cx - s * 0.30, cy - s * 0.48, cx + s * 0.30, cy + s * 0.04), fill=col)
        dr.line((cx, cy - s * 0.44, cx, cy - s * 0.88), fill=col, width=lw)
        dr.line((cx, cy + s * 0.52, cx, cy + s * 0.88), fill=col, width=lw)
        dr.rectangle((cx - s * 0.14, cy + s * 0.06, cx + s * 0.14, cy + s * 0.15), fill=dark)
        dr.line((cx - s * 0.72, cy + s * 0.42, cx + s * 0.72, cy - s * 0.18), fill=col, width=max(2, int(round(s2 * 0.065))))
    elif label == "Bass":
        dr.ellipse((cx - s * 0.42, cy - s * 0.44, cx - s * 0.06, cy - s * 0.08), fill=col)
        pts = [
            (cx - s * 0.26, cy - s * 0.34),
            (cx - s * 0.10, cy - s * 0.66),
            (cx + s * 0.28, cy - s * 0.56),
            (cx + s * 0.36, cy - s * 0.14),
            (cx + s * 0.20, cy + s * 0.28),
            (cx - s * 0.18, cy + s * 0.58),
            (cx - s * 0.54, cy + s * 0.78),
        ]
        dr.line(pts, fill=col, width=max(3, int(round(s2 * 0.105))), joint="curve")
        dr.ellipse((cx + s * 0.54, cy - s * 0.44, cx + s * 0.78, cy - s * 0.20), fill=col)
        dr.ellipse((cx + s * 0.54, cy + s * 0.00, cx + s * 0.78, cy + s * 0.24), fill=col)
    elif label == "Drums":
        dr.line((cx - s * 0.66, cy - s * 0.76, cx + s * 0.56, cy - s * 0.16), fill=col, width=lw)
        dr.line((cx + s * 0.66, cy - s * 0.76, cx - s * 0.56, cy - s * 0.16), fill=col, width=lw)
        dr.rounded_rectangle((cx - s * 0.68, cy - s * 0.06, cx + s * 0.68, cy + s * 0.76), radius=s * 0.22, fill=col)
        dw = max(2, int(round(s2 * 0.065)))
        dr.line((cx - s * 0.62, cy + s * 0.16, cx + s * 0.62, cy + s * 0.16), fill=dark, width=dw)
        dr.line((cx - s * 0.36, cy + s * 0.18, cx - s * 0.16, cy + s * 0.70), fill=dark, width=dw)
        dr.line((cx + s * 0.36, cy + s * 0.18, cx + s * 0.16, cy + s * 0.70), fill=dark, width=dw)
    elif label == "Synth":
        pts = [
            (cx - s * 0.84, cy + s * 0.16), (cx - s * 0.42, cy - s * 0.56),
            (cx + s * 0.02, cy + s * 0.56), (cx + s * 0.44, cy - s * 0.56), (cx + s * 0.84, cy + s * 0.16),
        ]
        dr.line(pts, fill=col, width=max(3, int(round(s2 * 0.095))))
    elif label == "Brass":
        dr.line((cx - s * 0.82, cy + s * 0.08, cx + s * 0.40, cy + s * 0.08), fill=col, width=lw)
        dr.polygon([(cx + s * 0.32, cy + s * 0.02), (cx + s * 0.86, cy - s * 0.42),
                    (cx + s * 0.86, cy + s * 0.54), (cx + s * 0.32, cy + s * 0.14)], fill=col)
        dr.rounded_rectangle((cx - s * 0.36, cy - s * 0.28, cx + s * 0.10, cy + s * 0.28), radius=s * 0.12, fill=col)
    elif label == "Winds":
        tmp = Image.new("RGBA", (s2, s2), (0, 0, 0, 0))
        td = ImageDraw.Draw(tmp)
        td.rounded_rectangle((cx - s * 0.84, cy - s * 0.14, cx + s * 0.64, cy + s * 0.14), radius=s * 0.12, fill=col)
        td.polygon([(cx + s * 0.54, cy - s * 0.14), (cx + s * 0.88, cy - s * 0.34),
                    (cx + s * 0.88, cy + s * 0.34), (cx + s * 0.54, cy + s * 0.14)], fill=col)
        for dx in (-0.38, -0.08, 0.22):
            td.ellipse((cx + s * (dx - 0.075), cy - s * 0.075, cx + s * (dx + 0.075), cy + s * 0.075), fill=dark)
        im = tmp.rotate(43, resample=Image.Resampling.BICUBIC)
    else:
        dr.ellipse((cx - s * 0.70, cy + s * 0.29, cx - s * 0.18, cy + s * 0.67), fill=col)
        dr.ellipse((cx + s * 0.08, cy + s * 0.15, cx + s * 0.60, cy + s * 0.53), fill=col)
        dr.line([(cx - s * 0.21, cy + s * 0.42), (cx - s * 0.21, cy - s * 0.52),
                 (cx + s * 0.57, cy - s * 0.70), (cx + s * 0.57, cy + s * 0.28)], fill=col, width=lw)

    return im.resize((sz, sz), Image.Resampling.LANCZOS)


@nb.njit(nogil=True, fastmath=True, cache=True)
def _press_vinyl_numba(
    s: int,
    pr: float, pg: float, pb: float,
    sr: float, sg: float, sb: float,
    has_lbl: bool,
    lbl_rgb: np.ndarray,
    lbl_ox: int, lbl_oy: int, lbl_px: int,
    label_dim: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Direct Numba AVX2 vinyl record + sheen generator (~6ms vs 174ms NumPy+PIL!)."""
    vY = np.zeros((s, s), dtype=np.uint8)
    vU = np.full((s, s), 128, dtype=np.uint8)
    vV = np.full((s, s), 128, dtype=np.uint8)
    vA = np.zeros((s, s), dtype=np.uint8)
    shY = np.zeros((s, s), dtype=np.uint8)
    shU = np.full((s, s), 128, dtype=np.uint8)
    shV = np.full((s, s), 128, dtype=np.uint8)
    shA = np.zeros((s, s), dtype=np.uint8)

    stops_p = np.array([0.0, 0.105, 0.145, 0.24, 0.44, 0.54, 0.595, 0.65, 0.77, 0.92, 1.0], dtype=np.float32)
    stops_r = np.array([10.0, 126.0, 52.0, 11.0, 39.0, 11.0, 104.0, 19.0, 52.0, 22.0, 10.0], dtype=np.float32)
    stops_g = np.array([10.0, 109.0, 46.0, 11.0, 36.0, 11.0, 96.0, 19.0, 47.0, 20.0, 10.0], dtype=np.float32)
    stops_b = np.array([15.0, 99.0, 45.0, 16.0, 44.0, 15.0, 98.0, 25.0, 54.0, 26.0, 15.0], dtype=np.float32)
    bands = np.array([0.479, 0.492, 0.594, 0.693, 0.814, 0.918, 0.971], dtype=np.float32)
    sh_p = np.array([0.0, 0.16, 0.225, 0.253, 0.33, 0.50, 0.66, 0.725, 0.753, 0.83, 1.0], dtype=np.float32)
    sh_v = np.array([0.0, 0.0, 0.15, 0.045, 0.0, 0.0, 0.0, 0.15, 0.045, 0.0, 0.0], dtype=np.float32)

    p_y = int(min(255.0, max(0.0, 0.299 * pr + 0.587 * pg + 0.114 * pb + 0.5)))
    p_u = int(min(255.0, max(0.0, -0.168736 * pr - 0.331264 * pg + 0.5 * pb + 128.5)))
    p_v = int(min(255.0, max(0.0, 0.5 * pr - 0.418688 * pg - 0.081312 * pb + 128.5)))

    half = s * 0.5
    inv_half = 1.0 / half
    inv_tau = 1.0 / (2.0 * math.pi)
    inv_g_span = 82.0 / (0.976 - 0.496)

    for yy in range(s):
        dy = (yy + 0.5 - half) * inv_half
        dy2 = dy * dy
        for xx in range(s):
            dx = (xx + 0.5 - half) * inv_half
            r2 = dx * dx + dy2
            if r2 > 1.0:
                continue
            r = math.sqrt(r2)
            # Outer AA alpha
            da = (0.996 - r) * 125.0
            if da <= 0.0:
                continue
            if da > 1.0:
                da = 1.0
            vA[yy, xx] = int(da * 255.0 + 0.5)

            if r <= 0.026:
                cr, cg, cb = 8.0, 6.0, 8.0
            elif r <= 0.031:
                cr, cg, cb = pr * 0.85, pg * 0.85, pb * 0.85
            elif r <= 0.465:
                if has_lbl:
                    ly = yy - lbl_oy
                    lx = xx - lbl_ox
                    if 0 <= ly < lbl_px and 0 <= lx < lbl_px:
                        cr = float(lbl_rgb[ly, lx, 0])
                        cg = float(lbl_rgb[ly, lx, 1])
                        cb = float(lbl_rgb[ly, lx, 2])
                        if label_dim > 0.005:
                            inv_d = 1.0 - label_dim
                            cr = cr * inv_d + 8.0 * label_dim
                            cg = cg * inv_d + 10.0 * label_dim
                            cb = cb * inv_d + 16.0 * label_dim
                    else:
                        cr, cg, cb = pr * 0.75 + sr * 0.25, pg * 0.75 + sg * 0.25, pb * 0.75 + sb * 0.25
                else:
                    cr, cg, cb = pr * 0.75 + sr * 0.25, pg * 0.75 + sg * 0.25, pb * 0.75 + sb * 0.25
                if abs(r - 0.465) < 0.0045:
                    cr = cr * 0.44 + pr * 0.56
                    cg = cg * 0.44 + pg * 0.56
                    cb = cb * 0.44 + pb * 0.56
            else:
                a_rad = math.atan2(dy, dx)
                if a_rad < 0.0:
                    a_rad += 2.0 * math.pi
                ang = a_rad * inv_tau
                # Conic disc sheen lookup
                k = 0
                while k < 9 and ang > stops_p[k + 1]:
                    k += 1
                f_k = (ang - stops_p[k]) / (stops_p[k + 1] - stops_p[k])
                cr = stops_r[k] + (stops_r[k + 1] - stops_r[k]) * f_k
                cg = stops_g[k] + (stops_g[k + 1] - stops_g[k]) * f_k
                cb = stops_b[k] + (stops_b[k + 1] - stops_b[k]) * f_k

                if 0.496 <= r <= 0.976:
                    rp = (r - 0.496) * inv_g_span
                    rid = math.floor(rp)
                    if abs(rp - rid - 0.5) < 0.22:
                        rnd = math.sin(rid * 12.9898 + 78.233) * 43758.5453
                        rnd = rnd - math.floor(rnd)
                        ga = 0.11 + 0.26 * rnd
                        inv_ga = 1.0 - ga
                        cr = cr * inv_ga + sr * ga
                        cg = cg * inv_ga + sg * ga
                        cb = cb * inv_ga + sb * ga

                for bi in range(7):
                    db = abs(r - bands[bi])
                    if db < 0.006:
                        cr, cg, cb = 8.0, 6.0, 8.0
                        if db < 0.0022:
                            cr = cr * 0.52 + pr * 0.48
                            cg = cg * 0.52 + pg * 0.48
                            cb = cb * 0.52 + pb * 0.48
                        break

                if 0.978 <= r <= 0.996:
                    cr = cr * 0.25 + pr * 0.75
                    cg = cg * 0.25 + pg * 0.75
                    cb = cb * 0.25 + pb * 0.75
                elif abs(r - 0.465) < 0.0045:
                    cr = cr * 0.44 + pr * 0.56
                    cg = cg * 0.44 + pg * 0.56
                    cb = cb * 0.44 + pb * 0.56

                # Stationary sheen ring (0.468..0.990)
                if 0.468 <= r <= 0.990:
                    s_rad = a_rad + 0.32
                    if s_rad >= 2.0 * math.pi:
                        s_rad -= 2.0 * math.pi
                    sang = s_rad * inv_tau
                    sk = 0
                    while sk < 9 and sang > sh_p[sk + 1]:
                        sk += 1
                    sf = (sang - sh_p[sk]) / (sh_p[sk + 1] - sh_p[sk])
                    sa_v = sh_v[sk] + (sh_v[sk + 1] - sh_v[sk]) * sf
                    if sa_v > 0.002:
                        shY[yy, xx] = p_y
                        shU[yy, xx] = p_u
                        shV[yy, xx] = p_v
                        shA[yy, xx] = int(sa_v * 255.0 + 0.5)

            y_v = 0.299 * cr + 0.587 * cg + 0.114 * cb + 0.5
            u_v = -0.168736 * cr - 0.331264 * cg + 0.5 * cb + 128.5
            vv_v = 0.5 * cr - 0.418688 * cg - 0.081312 * cb + 128.5
            vY[yy, xx] = 0 if y_v < 0.0 else (255 if y_v > 255.0 else int(y_v))
            vU[yy, xx] = 0 if u_v < 0.0 else (255 if u_v > 255.0 else int(u_v))
            vV[yy, xx] = 0 if vv_v < 0.0 else (255 if vv_v > 255.0 else int(vv_v))
    return vY, vU, vV, vA, shY, shU, shV, shA


def _press_vinyl_record(
    size: int,
    primary_rgb: tuple[int, int, int],
    secondary_rgb: tuple[int, int, int],
    art_img: Image.Image | None,
    exposure: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bake 82-groove vinyl record + album center label + stationary conic sheen via Numba (~6ms)."""
    s = size
    label_r = 0.465
    if art_img is not None:
        lbl_px = max(16, int(round(s * label_r)))
        lbl = _cover_crop(art_img, lbl_px, lbl_px)
        if abs(exposure["labelGain"] - 1.0) > 0.01:
            lbl = ImageEnhance.Brightness(lbl).enhance(exposure["labelGain"])
        lbl_rgb = np.array(lbl, dtype=np.uint8, copy=True)
        ox = (s - lbl_px) // 2
        oy = (s - lbl_px) // 2
        has_lbl = True
    else:
        lbl_rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        lbl_px = ox = oy = 0
        has_lbl = False
    return _press_vinyl_numba(
        s,
        float(primary_rgb[0]), float(primary_rgb[1]), float(primary_rgb[2]),
        float(secondary_rgb[0]), float(secondary_rgb[1]), float(secondary_rgb[2]),
        has_lbl, lbl_rgb, ox, oy, lbl_px, float(exposure["labelDim"]),
    )


def _bake_room_base(
    w: int,
    h: int,
    atmo: dict[str, Any],
    art_img: Image.Image | None,
    exposure: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Bake blurred cover wash + scrim + atmospheric glows + vignette + header shade into NV12."""
    base_rgb = _hex_to_rgb(atmo["base"])
    prim_rgb = _hex_to_rgb(atmo["primary"])
    sec_rgb = _hex_to_rgb(atmo["secondary"])
    has_vinyl = bool(atmo.get("vinyl"))

    # Render backdrop at 320x180 (same fast soft resolution as stageCanvasRenderer.ts) then bilinear upscale.
    bw, bh = 320, 180
    bg = Image.new("RGBA", (bw, bh), (*base_rgb, 255))
    if art_img is not None:
        blur_r = 10.0 if has_vinyl else 5.0
        wash = _cover_crop(art_img, bw, bh).filter(ImageFilter.GaussianBlur(radius=blur_r))
        wash_rgba = wash.convert("RGBA")
        # 94% alpha blend
        wa = np.asarray(wash_rgba, dtype=np.uint8).copy()
        wa[:, :, 3] = 240
        bg.alpha_composite(Image.fromarray(wa, mode="RGBA"))
    else:
        _draw_radial_mist_pil(bg, bw * 0.24, bh * 0.16, bw * 0.38, bh * 0.62, prim_rgb, 0.65)
        _draw_radial_mist_pil(bg, bw * 0.70, bh * 0.74, bw * 0.43, bh * 0.54, sec_rgb, 0.58)

    # Scrim tint
    scrim_rgb = _tint_rgb(base_rgb, (7, 8, 13), 0.50)
    scrim_a = int(round(_clamp(exposure["scrimAlpha"], 0.0, 1.0) * 255))
    bg.alpha_composite(Image.new("RGBA", (bw, bh), (*scrim_rgb, scrim_a)))

    # Warm atmospheric corner glows
    glow_a = _tint_rgb(prim_rgb, base_rgb, 0.34) if art_img is not None else _tint_rgb(prim_rgb, (195, 87, 33), 0.55)
    glow_b = _tint_rgb(sec_rgb, base_rgb, 0.30) if art_img is not None else _tint_rgb(sec_rgb, (38, 80, 107), 0.55)
    _draw_radial_mist_pil(bg, bw * 0.28, -bh * 0.05, bw * 0.34, bh * 0.95, glow_a, 0.21)
    _draw_radial_mist_pil(bg, bw * 0.51, bh * 1.06, bw * 0.42, bh * 0.72, glow_a, 0.15)
    _draw_radial_mist_pil(bg, bw * 0.81, bh * 0.74, bw * 0.45, bh * 0.87, glow_b, 0.20)

    # Radial vignette
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    vx = (xx - bw * 0.56) / (bw * 0.64)
    vy = (yy - bh * 0.48) / (bw * 0.64)
    vr = np.sqrt(vx * vx + vy * vy)
    v_alpha = np.interp(vr, [0.0, 0.22, 0.64, 1.0], [0.08, 0.08, 0.26, 0.68])
    vig = np.empty((bh, bw, 4), dtype=np.uint8)
    vig[:, :, 0], vig[:, :, 1], vig[:, :, 2] = 8, 7, 12
    vig[:, :, 3] = np.clip(v_alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    bg.alpha_composite(Image.fromarray(vig, mode="RGBA"))

    # Subtle vinyl drop shadow
    if has_vinyl:
        br = bh * 0.47
        _draw_radial_mist_pil(bg, bw * 0.754 - br * 0.14, bh * 0.512 + br * 0.10, br * 1.20, br * 1.14, (5, 4, 8), 0.44)

    # Upscale smooth backdrop to full WxH
    full = bg.convert("RGB").resize((w, h), Image.Resampling.BILINEAR).convert("RGBA")

    # Top header shade gradient
    u = min(w / 1920.0, h / 1080.0)
    shade_h = max(1, int(round(140.0 * u)))
    sy = np.linspace(0.0, 1.0, shade_h, dtype=np.float32)[:, None]
    sa = np.where(sy <= 0.55, 0.44 - (sy / 0.55) * 0.22, 0.22 * (1.0 - (sy - 0.55) / 0.45))
    sh_arr = np.empty((shade_h, w, 4), dtype=np.uint8)
    sh_arr[:, :, 0], sh_arr[:, :, 1], sh_arr[:, :, 2] = 10, 8, 14
    sh_arr[:, :, 3] = np.clip(sa * 255.0 + 0.5, 0, 255).astype(np.uint8)
    full.alpha_composite(Image.fromarray(sh_arr, mode="RGBA"), dest=(0, 0))

    return _rgb_array_to_nv12(np.asarray(full.convert("RGB"), dtype=np.uint8))


def _editorial_layout(lanes: list[str], width: int, height: int) -> dict[str, Any]:
    u = min(width / 1920.0, height / 1080.0)
    expanded = ("drums" not in lanes) and ("vocals" not in lanes) and len(lanes) > 0
    visible = [ln for ln in STAGE_LANE_KEYS if ln in lanes]
    key_top = height - (185.0 if expanded else 120.0) * u
    key_bottom = height - (60.0 if expanded else 32.0) * u
    waterfall_top = 182.0 * u if expanded else key_top - 159.0 * u
    left = width * 0.149
    right = width * 0.969
    receptor_x = left + 0.175 * (right - left)
    top = 112.0 * u
    bottom = waterfall_top - 26.0 * u
    row_h = (bottom - top) / max(1, len(visible))
    rows = []
    for ln in STAGE_LANE_KEYS:
        if expanded or ln not in visible:
            rows.append(0.0)
        else:
            idx = visible.index(ln)
            text_space = 27.0 if ln in ("harmony", "vocals") else 0.0
            rows.append(top + (idx + 0.5) * row_h + text_space * u)
    staff_h = min(82.0 * u, row_h * 0.44)
    return {
        "u": u,
        "expanded": expanded,
        "left": left,
        "right": right,
        "receptorX": receptor_x,
        "top": top,
        "bottom": bottom,
        "rows": rows,
        "staffHeight": staff_h,
        "waterfallTop": waterfall_top,
        "keyTop": key_top,
        "keyBottom": key_bottom,
        "lyricY": rows[0] - 80.0 * u,
        "chordY": 143.0 * u if expanded else rows[1] - 80.0 * u,
        "keyLeft": width * 0.031,
        "keyRight": right,
    }


def _keyboard_geometry(left: float, right: float) -> list[dict[str, Any]]:
    unit = (right - left) / 36.0
    white = 0
    keys: list[dict[str, Any]] = []
    for i in range(61):
        midi = i + 36
        black = (midi % 12) in BLACK_KEY_MODS
        center = left + (white if black else (white + 0.5)) * unit
        if not black:
            white += 1
        keys.append({"midi": midi, "center": center, "black": black, "width": unit * (0.59 if black else 1.0)})
    return keys


def _waterfall_key_channel(key: dict[str, Any], white_unit: float) -> tuple[float, float]:
    if key["black"]:
        w = white_unit * 0.45
        return key["center"] - w * 0.5, w
    pc = key["midi"] % 12
    if (pc == 0 and key["midi"] < 96) or pc == 5:
        w = white_unit * 0.54
        return key["center"] - white_unit * 0.31, w
    if pc in (4, 11):
        w = white_unit * 0.54
        return key["center"] - white_unit * 0.23, w
    w = white_unit * (0.54 if key["midi"] == 96 else 0.48)
    return key["center"] - w * 0.5, w


def _bake_static_chrome(
    w: int,
    h: int,
    scene: dict[str, Any],
    layout: dict[str, Any],
    keys: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bake 0 Hz static chrome (header, icons, lane labels, staves, waterfall bed, C-guides, keybed)
    plus an isolated black-keys + C-labels overlay for clean lit-white-key restoration."""
    u = layout["u"]
    expanded = layout["expanded"]
    lanes = scene["activeLanes"]
    colors = {
        "vocals": "#F7D69B",
        "harmony": "#F6D294" if expanded else "#F0A88D",
        "bass": "#9BC9E8",
        "drums": PAPER_HEX,
    }
    paper_rgb = _hex_to_rgb(PAPER_HEX)
    coral_rgb = _hex_to_rgb(CORAL_HEX)
    lcoral_rgb = _hex_to_rgb(LIGHT_CORAL_HEX)

    chrome = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(chrome)

    # 1. Top-left header: 4/4 · Key · BPM
    cy = 48.0 * u
    key_left = layout["keyLeft"]
    right = layout["right"]
    f_meter = _get_font("sans_bold", 37.0 * u)
    meter_txt = f"{scene['meter']}/4"
    dr.text((key_left, cy), meter_txt, font=f_meter, fill=(*lcoral_rgb, 255), anchor="lm")
    cursor = key_left + dr.textlength(meter_txt, font=f_meter)

    key_obj = scene.get("key")
    if key_obj and key_obj.get("label"):
        dot_x = cursor + 18.0 * u
        r_dot = 4.0 * u
        dr.ellipse((dot_x - r_dot, cy - r_dot, dot_x + r_dot, cy + r_dot), fill=(*coral_rgb, 255))
        f_key = _get_font("serif_italic", 41.0 * u)
        key_x = dot_x + 20.0 * u
        k_lbl = str(key_obj["label"])
        dr.text((key_x, cy), k_lbl, font=f_key, fill=(*paper_rgb, 255), anchor="lm")
        cursor = key_x + min(174.0 * u, dr.textlength(k_lbl, font=f_key))

    bpm = scene.get("bpm") or 0
    if bpm > 0:
        bdot_x = cursor + 18.0 * u
        r_b = 3.2 * u
        dr.ellipse((bdot_x - r_b, cy - r_b, bdot_x + r_b, cy + r_b), fill=(255, 244, 228, 112))
        f_bpm = _get_font("sans_bold", 29.0 * u)
        dr.text((bdot_x + 16.0 * u, cy + 1.0 * u), f"{round(bpm)} BPM", font=f_bpm, fill=(255, 244, 228, 199), anchor="lm")

    # 2. Expanded top-right instrument legend OR 4-lane band labels + icons + staff lines
    if expanded:
        f_leg = _get_font("serif", 31.0 * u)
        edge = right
        det = scene.get("detectedInstruments") or []
        if len(det) >= 2:
            order = ["cello", "bass", "violin", "strings", "winds", "brass", "synth", "guitar", "keys", "piano"]
            total_n = sum(item.get("noteCount", 0) for item in det)
            min_share = max(1, total_n * 0.03)
            items = [it for it in det if it.get("id") != "vocals" and it.get("noteCount", 0) >= min_share]
            items.sort(key=lambda it: order.index(it["id"]) if it["id"] in order else 99)
            items = items[:4]
            for it in items:
                col_hex = EXPANDED_INSTRUMENT_COLORS.get(it["id"], colors["harmony"])
                col_rgb = _hex_to_rgb(col_hex)
                lbl = str(it["label"])
                dr.text((edge, cy), lbl, font=f_leg, fill=(*col_rgb, 255), anchor="rm")
                tw = min(145.0 * u, dr.textlength(lbl, font=f_leg))
                edge -= tw + 22.0 * u
                ico_sz = max(14, int(round(32.0 * u)))
                ico = _bake_instrument_icon_2x(lbl, ico_sz, col_rgb)
                chrome.alpha_composite(ico, dest=(int(round(edge - 14.0 * u - ico_sz / 2)), int(round(cy - ico_sz / 2))))
                edge -= 62.0 * u
        else:
            for lk in ("bass", "harmony"):
                if lk not in lanes:
                    continue
                lbl = scene["harmonyLabel"] if lk == "harmony" else "Bass"
                col_rgb = _hex_to_rgb(colors[lk])
                dr.text((edge, cy), lbl, font=f_leg, fill=(*col_rgb, 255), anchor="rm")
                tw = min(145.0 * u, dr.textlength(lbl, font=f_leg))
                edge -= tw + 22.0 * u
                ico_sz = max(14, int(round(32.0 * u)))
                ico = _bake_instrument_icon_2x(lbl, ico_sz, col_rgb)
                chrome.alpha_composite(ico, dest=(int(round(edge - 14.0 * u - ico_sz / 2)), int(round(cy - ico_sz / 2))))
                edge -= 62.0 * u
    else:
        f_lane = _get_font("serif", 43.0 * u)
        left_x = layout["left"]
        staff_h = layout["staffHeight"]
        for lane in lanes:
            idx = STAGE_LANE_KEYS.index(lane)
            ry = layout["rows"][idx]
            col_rgb = _hex_to_rgb(colors[lane])
            title = scene["harmonyLabel"] if lane == "harmony" else lane.title()
            ico_sz = max(16, int(round(36.0 * u)))
            ico = _bake_instrument_icon_2x(title, ico_sz, col_rgb)
            chrome.alpha_composite(ico, dest=(int(round(key_left + 18.0 * u - ico_sz / 2)), int(round(ry - ico_sz / 2))))
            dr.text((key_left + 48.0 * u, ry), title, font=f_lane, fill=(*paper_rgb, 255), anchor="lm")
            offsets = (-1, 0, 1) if lane == "drums" else (-2, -1, 0, 1, 2)
            for off_i in offsets:
                ly = ry + off_i * (31.0 * u if lane == "drums" else staff_h / 4.0)
                la = 51 if off_i == 0 else 32
                dr.rectangle((left_x, ly - 0.65 * u, right, ly + 0.65 * u), fill=(*paper_rgb, la))

    # 3. Waterfall bed gradient + C-octave guides + full 61-key piano keybed
    has_waterfall = any(ln != "drums" for ln in lanes)
    kb_top_overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if has_waterfall:
        wf_top = layout["waterfallTop"]
        k_top = layout["keyTop"]
        k_bot = layout["keyBottom"]
        k_right = layout["keyRight"]
        bed_top = max(wf_top, k_top - 165.0 * u) if expanded else wf_top
        bt_i, kt_i = int(round(bed_top)), int(round(k_top))
        kl_i, kr_i = int(round(key_left)), int(round(k_right))
        if kt_i > bt_i and kr_i > kl_i:
            by = np.linspace(0.0, 1.0, kt_i - bt_i, dtype=np.float32)[:, None]
            ba = by * (0.34 if expanded else 0.42) * 255.0
            bed_arr = np.empty((kt_i - bt_i, kr_i - kl_i, 4), dtype=np.uint8)
            bed_arr[:, :, 0], bed_arr[:, :, 1], bed_arr[:, :, 2] = 9, 7, 13
            bed_arr[:, :, 3] = np.clip(ba + 0.5, 0, 255).astype(np.uint8)
            chrome.alpha_composite(Image.fromarray(bed_arr, mode="RGBA"), dest=(kl_i, bt_i))

        wt_i = int(round(wf_top))
        if kt_i > wt_i:
            gy = np.linspace(0.0, 1.0, kt_i - wt_i, dtype=np.float32)
            ga = np.clip(gy * 0.16 * 255.0 + 0.5, 0, 255).astype(np.uint8)
            g_col = np.empty((kt_i - wt_i, 2, 4), dtype=np.uint8)
            g_col[:, :, 0], g_col[:, :, 1], g_col[:, :, 2] = 248, 233, 206
            g_col[:, :, 3] = ga[:, None]
            g_img = Image.fromarray(g_col, mode="RGBA")
            for k in keys:
                if k["midi"] % 12 == 0:
                    chrome.alpha_composite(g_img, dest=(int(round(k["center"] - 0.6 * u)), wt_i))

        # Full keybed
        kh = k_bot - k_top
        gap = 1.65 * u
        dr.rectangle((key_left - gap, k_top, k_right + gap, k_bot + gap), fill=(17, 15, 19, 255))

        def _make_key_grad(hh: int, is_black: bool) -> Image.Image:
            t_arr = np.linspace(0.0, 1.0, max(2, hh), dtype=np.float32)
            stops = np.array([0.0, 0.17, 0.92, 1.0], dtype=np.float32)
            cols = np.array(
                [[9, 9, 12], [33, 29, 35], [43, 39, 44], [11, 9, 12]] if is_black
                else [[146, 143, 136], [216, 212, 201], [232, 226, 214], [166, 160, 152]],
                dtype=np.float32,
            )
            strip = np.empty((max(2, hh), 1, 4), dtype=np.uint8)
            for ch in range(3):
                strip[:, 0, ch] = np.clip(np.interp(t_arr, stops, cols[:, ch]) + 0.5, 0, 255).astype(np.uint8)
            strip[:, 0, 3] = 255
            return Image.fromarray(strip, mode="RGBA")

        wh_i = max(2, int(round(kh)))
        bh_i = max(2, int(round(kh * 0.61)))
        w_grad = _make_key_grad(wh_i, False)
        b_grad = _make_key_grad(bh_i, True)
        rad = max(1, int(round(3.0 * u)))
        kt_int = int(round(k_top))

        # Draw white keys onto chrome
        for k in keys:
            if k["black"]:
                continue
            kx0 = int(round(k["center"] - k["width"] / 2 + gap / 2))
            kw = max(2, int(round(k["width"] - gap)))
            tile = w_grad.resize((kw, wh_i), Image.Resampling.NEAREST)
            mask = Image.new("L", (kw, wh_i), 0)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, kw - 1, wh_i - 1), radius=rad, fill=255)
            chrome.paste(tile, (kx0, kt_int), mask)

        # Draw black keys + C2..C7 labels onto BOTH chrome and kb_top_overlay
        dr_top = ImageDraw.Draw(kb_top_overlay)
        for k in keys:
            if not k["black"]:
                continue
            kx0 = int(round(k["center"] - k["width"] / 2 + gap / 2))
            kw = max(2, int(round(k["width"] - gap)))
            tile = b_grad.resize((kw, bh_i), Image.Resampling.NEAREST)
            mask = Image.new("L", (kw, bh_i), 0)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, kw - 1, bh_i - 1), radius=rad, fill=255)
            chrome.paste(tile, (kx0, kt_int), mask)
            kb_top_overlay.paste(tile, (kx0, kt_int), mask)

        f_oct = _get_font("sans_bold", (21.0 if expanded else 19.0) * u)
        oct_y = k_bot - 0.203 * kh
        for k in keys:
            if k["midi"] % 12 == 0:
                lbl = f"C{k['midi'] // 12 - 1}"
                dr.text((k["center"], oct_y), lbl, font=f_oct, fill=(16, 14, 20, 255), anchor="mm")
                dr_top.text((k["center"], oct_y), lbl, font=f_oct, fill=(16, 14, 20, 255), anchor="mm")

    cY, cU, cV, cA = _rgba_img_to_yuva(chrome)
    # Crop kb_top_overlay strictly to keybed rows for ultra-fast restoration per frame
    kt0 = max(0, int(math.floor(layout["keyTop"])) - 2)
    kt1 = min(h, int(math.ceil(layout["keyBottom"])) + 2)
    tY, tU, tV, tA = _rgba_img_to_yuva(kb_top_overlay.crop((0, kt0, w, kt1)))
    return cY, cU, cV, cA, tY, tU, tV, tA


def _bake_circle_sprite(radius: float, fill_rgb: tuple[int, int, int], stroke_rgb: tuple[int, int, int], stroke_w: float, stroke_a: int = 255) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pad = max(3, int(math.ceil(stroke_w)) + 2)
    sz = max(6, int(math.ceil((radius + pad) * 2)))
    s2 = sz * 2
    im = Image.new("RGBA", (s2, s2), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    c = s2 * 0.5
    r2 = radius * 2.0
    sw2 = max(1, int(round(stroke_w * 2.0)))
    dr.ellipse((c - r2, c - r2, c + r2, c + r2), fill=(*fill_rgb, 255), outline=(*stroke_rgb, stroke_a), width=sw2)
    return _rgba_img_to_yuva(im.resize((sz, sz), Image.Resampling.LANCZOS))


def _bake_pill_sprite(bw: float, bh: float, rad: float, fill_rgb: tuple[int, int, int], stroke_rgb: tuple[int, int, int], stroke_w: float, stroke_a: int = 255) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pad = max(3, int(math.ceil(stroke_w)) + 2)
    sw = max(6, int(math.ceil(bw + pad * 2)))
    sh = max(6, int(math.ceil(bh + pad * 2)))
    im = Image.new("RGBA", (sw * 2, sh * 2), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    x0 = (sw * 2 - bw * 2) * 0.5
    y0 = (sh * 2 - bh * 2) * 0.5
    dr.rounded_rectangle(
        (x0, y0, x0 + bw * 2, y0 + bh * 2),
        radius=rad * 2, fill=(*fill_rgb, 255), outline=(*stroke_rgb, stroke_a), width=max(1, int(round(stroke_w * 2))),
    )
    return _rgba_img_to_yuva(im.resize((sw, sh), Image.Resampling.LANCZOS))


def _bake_triangle_sprite(half: float, fill_rgb: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sw = max(8, int(math.ceil(half * 2 + 4)))
    sh = max(8, int(math.ceil(half * 1.15 + 4)))
    im = Image.new("RGBA", (sw * 2, sh * 2), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    cx = sw
    dr.polygon([(cx - half * 2, 2), (cx + half * 2, 2), (cx, 2 + half * 2 * 1.08)], fill=(*fill_rgb, 255))
    return _rgba_img_to_yuva(im.resize((sw, sh), Image.Resampling.LANCZOS))


def _bake_mist_sprite(rx: float, ry: float, rgb: tuple[int, int, int], alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sw = max(8, int(math.ceil(rx * 2)))
    sh = max(8, int(math.ceil(ry * 2)))
    im = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    _draw_radial_mist_pil(im, sw * 0.5, sh * 0.5, rx, ry, rgb, alpha)
    return _rgba_img_to_yuva(im)


def _bake_text_sprite(
    text: str,
    font_kind: str,
    px: float,
    rgb: tuple[int, int, int],
    *,
    mist_rgb: tuple[int, int, int] = (10, 7, 10),
    mist_alpha: float = 0.60,
    underline_rgb: tuple[int, int, int] | None = None,
    underline_dy: float = 22.0,
    underline_h: float = 3.5,
    max_w: float = 400.0,
    u: float = 1.0,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float, int, int]:
    """Pre-rasterize one chord/lyric/cue string with soft dark mist backing into a YUVA sprite.
    Returns ((sY, sU, sV, sA), measured_text_span, ox, oy) where (ox, oy) is anchor (left, middle) offset."""
    use_kind = "cjk" if _has_cjk(text) else font_kind
    font = _get_font(use_kind, px)
    tmp_dr = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    raw_w = float(tmp_dr.textlength(text, font=font))
    span = min(max_w, max(4.0, raw_w))
    pad_x = max(14, int(round(30.0 * u)))
    pad_y = max(16, int(round(32.0 * u)))
    sw = int(math.ceil(span)) + pad_x * 2
    sh = int(math.ceil(px * 1.4)) + pad_y * 2
    im = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    cy = sh * 0.5
    if mist_alpha > 0.01:
        _draw_radial_mist_pil(im, pad_x + span * 0.5, cy, span * 0.45 + 26.0 * u, 24.0 * u, mist_rgb, mist_alpha)
    dr = ImageDraw.Draw(im)
    dr.text((pad_x, cy), text, font=font, fill=(*rgb, 255), anchor="lm")
    if underline_rgb is not None:
        uy = cy + underline_dy
        dr.rectangle((pad_x, uy, pad_x + span, uy + max(1.5, underline_h)), fill=(*underline_rgb, 255))
    return _rgba_img_to_yuva(im), span, pad_x, int(round(cy))


def _bake_intertitle_sprite(text: str, w: int, u: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    font = _get_font("serif", 40.0 * u)
    tmp_dr = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    tw = min(w * 0.35, float(tmp_dr.textlength(text, font=font)))
    line_len = int(round(144.0 * u))
    gap = int(round(28.0 * u))
    sw = int(math.ceil(tw)) + (gap + line_len) * 2 + 16
    sh = max(32, int(round(72.0 * u)))
    im = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    cx, cy = sw * 0.5, sh * 0.5
    dr.text((cx, cy), text, font=font, fill=(*_hex_to_rgb(PAPER_HEX), 255), anchor="mm")
    # Flanking gradient hairlines
    arr = np.asarray(im, dtype=np.uint8).copy()
    ly = int(round(cy))
    for sign in (-1, 1):
        x_start = int(round(cx + sign * (tw * 0.5 + gap)))
        for k in range(line_len):
            xx = x_start + sign * k
            if 0 <= xx < sw:
                a = int(round((1.0 - k / max(1, line_len)) * 0.64 * 255))
                if ly < sh:
                    arr[ly, xx] = [255, 239, 208, max(int(arr[ly, xx, 3]), a)]
                if ly + 1 < sh and u > 0.65:
                    arr[ly + 1, xx] = [255, 239, 208, max(int(arr[ly + 1, xx, 3]), a // 2)]
    return _rgba_img_to_yuva(Image.fromarray(arr, mode="RGBA"))


# ---------------------------------------------------------------------------
# Numba AVX2 Direct-NV12 Primitives (disk-cached LLVM machine code, nogil!)
# ---------------------------------------------------------------------------

@nb.njit(nogil=True, fastmath=True, cache=True)
def _fill_rect_nv12(
    Y: np.ndarray, UV: np.ndarray,
    x0: int, y0: int, x1: int, y1: int,
    cy: int, cu: int, cv: int, alpha: int,
    cl_x0: int, cl_y0: int, cl_x1: int, cl_y1: int,
) -> None:
    if x0 < cl_x0:
        x0 = cl_x0
    if y0 < cl_y0:
        y0 = cl_y0
    if x1 > cl_x1:
        x1 = cl_x1
    if y1 > cl_y1:
        y1 = cl_y1
    if x1 <= x0 or y1 <= y0 or alpha <= 0:
        return
    h, w = Y.shape
    if alpha >= 254:
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                Y[yy, xx] = cy
        uy0 = y0 >> 1
        uy1 = (y1 + 1) >> 1
        if uy1 > (h >> 1):
            uy1 = h >> 1
        ux0 = (x0 >> 1) << 1
        ux1 = ((x1 + 1) >> 1) << 1
        if ux1 > w:
            ux1 = w
        for yy in range(uy0, uy1):
            for xx in range(ux0, ux1, 2):
                UV[yy, xx] = cu
                UV[yy, xx + 1] = cv
    else:
        inv = 255 - alpha
        cy_a = cy * alpha
        cu_a = cu * alpha
        cv_a = cv * alpha
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                Y[yy, xx] = (Y[yy, xx] * inv + cy_a) >> 8
        uy0 = y0 >> 1
        uy1 = (y1 + 1) >> 1
        if uy1 > (h >> 1):
            uy1 = h >> 1
        ux0 = (x0 >> 1) << 1
        ux1 = ((x1 + 1) >> 1) << 1
        if ux1 > w:
            ux1 = w
        for yy in range(uy0, uy1):
            for xx in range(ux0, ux1, 2):
                UV[yy, xx] = (UV[yy, xx] * inv + cu_a) >> 8
                UV[yy, xx + 1] = (UV[yy, xx + 1] * inv + cv_a) >> 8


@nb.njit(nogil=True, fastmath=True, cache=True)
def _fill_dashed_line_nv12(
    Y: np.ndarray, UV: np.ndarray,
    vertical: bool, pos: int, a0: int, a1: int,
    dash_on: int, dash_off: int,
    cy: int, cu: int, cv: int, alpha: int,
    cl_x0: int, cl_y0: int, cl_x1: int, cl_y1: int,
) -> None:
    if alpha <= 0 or a1 <= a0:
        return
    period = dash_on + dash_off
    inv = 255 - alpha
    cy_a = cy * alpha
    cu_a = cu * alpha
    cv_a = cv * alpha
    h, w = Y.shape
    if vertical:
        if pos < cl_x0 or pos >= cl_x1:
            return
        y0 = cl_y0 if a0 < cl_y0 else a0
        y1 = cl_y1 if a1 > cl_y1 else a1
        ux = (pos >> 1) << 1
        for yy in range(y0, y1):
            if ((yy - a0) % period) < dash_on:
                Y[yy, pos] = (Y[yy, pos] * inv + cy_a) >> 8
                if (yy & 1) == 0 and ux + 1 < w:
                    uy = yy >> 1
                    UV[uy, ux] = (UV[uy, ux] * inv + cu_a) >> 8
                    UV[uy, ux + 1] = (UV[uy, ux + 1] * inv + cv_a) >> 8
    else:
        if pos < cl_y0 or pos >= cl_y1:
            return
        x0 = cl_x0 if a0 < cl_x0 else a0
        x1 = cl_x1 if a1 > cl_x1 else a1
        uy = pos >> 1
        for xx in range(x0, x1):
            if ((xx - a0) % period) < dash_on:
                Y[pos, xx] = (Y[pos, xx] * inv + cy_a) >> 8
                if (xx & 1) == 0 and uy < (h >> 1) and xx + 1 < w:
                    UV[uy, xx] = (UV[uy, xx] * inv + cu_a) >> 8
                    UV[uy, xx + 1] = (UV[uy, xx + 1] * inv + cv_a) >> 8


@nb.njit(nogil=True, fastmath=True, cache=True)
def _blit_sprite_nv12(
    Y: np.ndarray, UV: np.ndarray,
    dst_x: int, dst_y: int,
    sY: np.ndarray, sU: np.ndarray, sV: np.ndarray, sA: np.ndarray,
    global_alpha: int,
    cl_x0: int, cl_y0: int, cl_x1: int, cl_y1: int,
) -> None:
    if global_alpha <= 0:
        return
    sh, sw = sY.shape
    x0 = 0
    if dst_x < cl_x0:
        x0 = cl_x0 - dst_x
    y0 = 0
    if dst_y < cl_y0:
        y0 = cl_y0 - dst_y
    x1 = sw
    if dst_x + sw > cl_x1:
        x1 = cl_x1 - dst_x
    y1 = sh
    if dst_y + sh > cl_y1:
        y1 = cl_y1 - dst_y
    if x1 <= x0 or y1 <= y0:
        return
    h, w = Y.shape
    for sy in range(y0, y1):
        dy = dst_y + sy
        even_y = (dy & 1) == 0
        uy = dy >> 1
        for sx in range(x0, x1):
            sa = int(sA[sy, sx])
            if sa == 0:
                continue
            a = sa if global_alpha >= 254 else ((sa * global_alpha) >> 8)
            if a <= 0:
                continue
            dx = dst_x + sx
            if a >= 254:
                Y[dy, dx] = sY[sy, sx]
                if even_y and (dx & 1) == 0 and dx + 1 < w and uy < (h >> 1):
                    UV[uy, dx] = sU[sy, sx]
                    UV[uy, dx + 1] = sV[sy, sx]
            else:
                inv = 255 - a
                Y[dy, dx] = (Y[dy, dx] * inv + int(sY[sy, sx]) * a) >> 8
                if even_y and (dx & 1) == 0 and dx + 1 < w and uy < (h >> 1):
                    UV[uy, dx] = (UV[uy, dx] * inv + int(sU[sy, sx]) * a) >> 8
                    UV[uy, dx + 1] = (UV[uy, dx + 1] * inv + int(sV[sy, sx]) * a) >> 8


@nb.njit(nogil=True, fastmath=True, cache=True)
def _blit_rotated_vinyl_nv12(
    Y: np.ndarray, UV: np.ndarray,
    cx: float, cy: float,
    vY: np.ndarray, vU: np.ndarray, vV: np.ndarray, vA: np.ndarray,
    angle: float, global_alpha: int,
) -> None:
    """Fast nearest/bilinear rotated vinyl composite over ONLY the vinyl bounding box."""
    s = vY.shape[0]
    half = s * 0.5
    h, w = Y.shape
    x0 = max(0, int(math.floor(cx - half)))
    y0 = max(0, int(math.floor(cy - half)))
    x1 = min(w, int(math.ceil(cx + half)))
    y1 = min(h, int(math.ceil(cy + half)))
    ca = math.cos(-angle)
    sa = math.sin(-angle)
    r2_max = half * half
    for dy in range(y0, y1):
        ry = dy + 0.5 - cy
        ry2 = ry * ry
        even_y = (dy & 1) == 0
        uy = dy >> 1
        for dx in range(x0, x1):
            rx = dx + 0.5 - cx
            if rx * rx + ry2 > r2_max:
                continue
            sx_f = rx * ca - ry * sa + half
            sy_f = rx * sa + ry * ca + half
            sx = int(sx_f)
            sy = int(sy_f)
            if sx < 0 or sy < 0 or sx >= s or sy >= s:
                continue
            va = int(vA[sy, sx])
            if va == 0:
                continue
            a = (va * global_alpha) >> 8
            if a <= 0:
                continue
            inv = 255 - a
            Y[dy, dx] = (Y[dy, dx] * inv + int(vY[sy, sx]) * a) >> 8
            if even_y and (dx & 1) == 0 and dx + 1 < w and uy < (h >> 1):
                UV[uy, dx] = (UV[uy, dx] * inv + int(vU[sy, sx]) * a) >> 8
                UV[uy, dx + 1] = (UV[uy, dx + 1] * inv + int(vV[sy, sx]) * a) >> 8


@nb.njit(nogil=True, fastmath=True, cache=True)
def _copy_region_nv12(
    dstY: np.ndarray, dstUV: np.ndarray,
    srcY: np.ndarray, srcUV: np.ndarray,
    x0: int, y0: int, x1: int, y1: int,
) -> None:
    h, w = dstY.shape
    if x0 < 0:
        x0 = 0
    if y0 < 0:
        y0 = 0
    if x1 > w:
        x1 = w
    if y1 > h:
        y1 = h
    for yy in range(y0, y1):
        for xx in range(x0, x1):
            dstY[yy, xx] = srcY[yy, xx]
    uy0 = y0 >> 1
    uy1 = (y1 + 1) >> 1
    if uy1 > (h >> 1):
        uy1 = h >> 1
    ux0 = (x0 >> 1) << 1
    ux1 = ((x1 + 1) >> 1) << 1
    if ux1 > w:
        ux1 = w
    for yy in range(uy0, uy1):
        for xx in range(ux0, ux1):
            dstUV[yy, xx] = srcUV[yy, xx]


@nb.njit(nogil=True, fastmath=True, cache=True)
def _compose_room_5hz(
    roomY: np.ndarray, roomUV: np.ndarray,
    staticY: np.ndarray, staticUV: np.ndarray,
    baseY: np.ndarray, baseUV: np.ndarray,
    has_vinyl: bool, vcx: float, vcy: float, angle: float, vinyl_alpha: int,
    vx0: int, vy0: int, vx1: int, vy1: int,
    vY: np.ndarray, vU: np.ndarray, vV: np.ndarray, vA: np.ndarray,
    shY: np.ndarray, shU: np.ndarray, shV: np.ndarray, shA: np.ndarray,
    vcY: np.ndarray, vcU: np.ndarray, vcV: np.ndarray, vcA: np.ndarray,
    sp_mote0Y: np.ndarray, sp_mote0U: np.ndarray, sp_mote0V: np.ndarray, sp_mote0A: np.ndarray,
    sp_mote1Y: np.ndarray, sp_mote1U: np.ndarray, sp_mote1V: np.ndarray, sp_mote1A: np.ndarray,
    mote_seed: np.ndarray, mote_y0: np.ndarray, mote_depth: np.ndarray, mote_is_sec: np.ndarray,
    t: float, key_top_i: int,
) -> None:
    h, w = roomY.shape
    roomY[:, :] = staticY
    roomUV[:, :] = staticUV
    if has_vinyl:
        _copy_region_nv12(roomY, roomUV, baseY, baseUV, vx0, vy0, vx1, vy1)
        _blit_rotated_vinyl_nv12(roomY, roomUV, vcx, vcy, vY, vU, vV, vA, angle, vinyl_alpha)
        half = shY.shape[0] >> 1
        _blit_sprite_nv12(roomY, roomUV, int(round(vcx)) - half, int(round(vcy)) - half, shY, shU, shV, shA, 255, vx0, vy0, vx1, vy1)
        # Re-apply cropped static chrome strictly inside the vinyl bounding box
        _blit_sprite_nv12(roomY, roomUV, vx0, vy0, vcY, vcU, vcV, vcA, 255, vx0, vy0, vx1, vy1)
    # 48 gentle ambient bokeh dust motes (baked at 5 Hz above room backdrop, clipped above piano keybed)
    mh0 = sp_mote0Y.shape[0] >> 1
    mw0 = sp_mote0Y.shape[1] >> 1
    mote_y_max = key_top_i if key_top_i > 0 else h
    for i in range(mote_seed.shape[0]):
        seed = mote_seed[i]
        depth = mote_depth[i]
        u_pos = (mote_y0[i] + t * 0.007 * (0.4 + depth)) % 1.0
        mx = int((1.0 - u_pos) * w)
        my = int(h * (((seed * 0.37) % 0.86 + 0.07) + 0.042 * math.sin(seed + t * 0.41)))
        if my >= mote_y_max:
            continue
        a_f = math.sin(u_pos * math.pi) * (0.64 + 0.36 * math.sin(seed + t * 1.37))
        if a_f < 0.06:
            continue
        ma = int(a_f * (95.0 + 75.0 * depth))
        if ma > 255:
            ma = 255
        if mote_is_sec[i] != 0:
            _blit_sprite_nv12(roomY, roomUV, mx - mw0, my - mh0, sp_mote1Y, sp_mote1U, sp_mote1V, sp_mote1A, ma, 0, 0, w, mote_y_max)
        else:
            _blit_sprite_nv12(roomY, roomUV, mx - mw0, my - mh0, sp_mote0Y, sp_mote0U, sp_mote0V, sp_mote0A, ma, 0, 0, w, mote_y_max)


@nb.njit(nogil=True, fastmath=True, cache=True)
def _precompute_frame_motion(
    total_frames: int, clip_start: float, fps: float,
    has_showcase: bool, showcase_drop: float,
    drop_times: np.ndarray,
    sec_starts: np.ndarray, sec_ends: np.ndarray, sec_chorus: np.ndarray,
    meas_arr: np.ndarray, meas_beats: np.ndarray, meter: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    out_drop = np.zeros(total_frames, dtype=np.float64)
    out_has_drop = np.zeros(total_frames, dtype=np.uint8)
    out_chorus = np.zeros(total_frames, dtype=np.uint8)
    out_beat = np.ones(total_frames, dtype=np.int32)
    out_phase = np.zeros(total_frames, dtype=np.float32)
    n_drops = drop_times.shape[0]
    n_secs = sec_starts.shape[0]
    n_meas = meas_arr.shape[0]
    sec_i = 0
    meas_i = 0
    for fi in range(total_frames):
        t = clip_start + fi / fps
        if has_showcase:
            out_drop[fi] = showcase_drop
            out_has_drop[fi] = 1
        else:
            for di in range(n_drops):
                d = drop_times[di]
                if t - 12.0 <= d <= t + 8.0:
                    out_drop[fi] = d
                    out_has_drop[fi] = 1
                    break
        while sec_i + 1 < n_secs and sec_ends[sec_i] < t:
            sec_i += 1
        if sec_i < n_secs and sec_starts[sec_i] <= t <= sec_ends[sec_i]:
            out_chorus[fi] = sec_chorus[sec_i]
        while meas_i + 1 < n_meas and meas_arr[meas_i + 1, 0] <= t:
            meas_i += 1
        if n_meas > 0 and meas_arr[meas_i, 1] > meas_arr[meas_i, 0]:
            idx_b = 0
            for kb in range(1, meter):
                bt = meas_beats[meas_i, kb]
                if bt >= 0.0 and bt <= t + 1e-4:
                    idx_b = kb
                else:
                    break
            st_b = meas_beats[meas_i, idx_b]
            en_b = meas_beats[meas_i, idx_b + 1] if (idx_b + 1 < meter and meas_beats[meas_i, idx_b + 1] >= 0.0) else meas_arr[meas_i, 1]
            span_b = en_b - st_b
            if span_b < 0.06:
                span_b = 0.06
            ph = (t - st_b) / span_b
            if ph < 0.0:
                ph = 0.0
            elif ph > 1.0:
                ph = 1.0
            out_beat[fi] = idx_b + 1
            out_phase[fi] = ph
    return out_drop, out_has_drop, out_chorus, out_beat, out_phase


@nb.njit(nogil=True, fastmath=True, cache=True)
def _score_clock(t: float, drop: float, speed: float) -> float:
    ramp = 1.8
    q = (t - drop) / ramp + 0.78
    if q <= 0.0:
        return t
    if q >= 1.0:
        return t + (speed - 1.0) * ramp * (q - 0.5)
    return t + (speed - 1.0) * ramp * (q * q * q * (1.0 - 0.5 * q))


@nb.njit(nogil=True, fastmath=True, cache=True)
def _project_time_h(at: float, t: float, drop: float, has_drop: bool, is_chorus: bool, span: float, receptor_x: float, track_w: float) -> float:
    if has_drop:
        hor = (_score_clock(at, drop, CHORUS_SPEED) - _score_clock(t, drop, CHORUS_SPEED)) / span
    else:
        hor = (at - t) * (CHORUS_SPEED if is_chorus else 1.0) / span
    return receptor_x + hor * track_w


@nb.njit(nogil=True, fastmath=True, cache=True)
def _distance_v(at: float, t: float, drop: float, has_drop: bool, is_chorus: bool, v_rush: float) -> float:
    if has_drop:
        return _score_clock(at, drop, v_rush) - _score_clock(t, drop, v_rush)
    return (at - t) * (v_rush if is_chorus else 1.0)


@nb.njit(nogil=True, fastmath=True, cache=True)
def _render_dynamic_frame_nv12(
    Y: np.ndarray, UV: np.ndarray,
    roomY: np.ndarray, roomUV: np.ndarray,
    t: float, drop: float, has_drop: bool, is_chorus: bool,
    cur_beat: int, beat_phase: float,
    # Layout scalars
    expanded: bool, u: float, left: float, right: float, receptor_x: float,
    top: float, bottom: float, wf_top: float, key_top: float, key_bottom: float,
    key_left: float, staff_h: float, chord_y: float, lyric_y: float,
    bar_seconds: float, meter: int,
    rows: np.ndarray,
    # Measures & beats: [M, 3] (start, end, even) and [M, 4] beat timestamps
    meas_arr: np.ndarray, meas_beats: np.ndarray,
    # Voice steps: concatenated across lanes 0..2: voice_offs[4], voice_low[3], voice_high[3],
    # v_start, v_end, v_midi, v_yuv[3, 3] (normal), v_lit_yuv[3, 3]
    voice_active: np.ndarray, voice_offs: np.ndarray, voice_low: np.ndarray, voice_high: np.ndarray,
    v_start: np.ndarray, v_end: np.ndarray, v_midi: np.ndarray,
    v_yuv: np.ndarray, v_dim_yuv: np.ndarray, v_lit_yuv: np.ndarray,
    # Drum hits: d_time, d_kind (0=kick,1=snare,2=hat), d_accent (0/1)
    drums_active: bool, d_time: np.ndarray, d_kind: np.ndarray, d_accent: np.ndarray,
    # Waterfall notes (sorted by startTime): wf_start, wf_end, wf_max_end, wf_key_idx, wf_x0, wf_x1, wf_accent, wf_yuv[N,3], wf_lit_yuv[N,3]
    has_waterfall: bool, wf_speed: float,
    wf_start: np.ndarray, wf_end: np.ndarray, wf_max_end: np.ndarray,
    wf_key_idx: np.ndarray, wf_x0: np.ndarray, wf_x1: np.ndarray, wf_accent: np.ndarray,
    wf_yuv: np.ndarray, wf_lit_yuv: np.ndarray,
    # 61 piano keys geometry: k_x0, k_x1, k_black, k_center
    k_x0: np.ndarray, k_x1: np.ndarray, k_black: np.ndarray,
    # Keybed black-key + C-label top overlay (rows kt0..kt1)
    kt0: int, ktY: np.ndarray, ktU: np.ndarray, ktV: np.ndarray, ktA: np.ndarray,
    # Pre-baked AA drum / cursor / dot sprites
    sp_kick_aY: np.ndarray, sp_kick_aU: np.ndarray, sp_kick_aV: np.ndarray, sp_kick_aA: np.ndarray,
    sp_kick_nY: np.ndarray, sp_kick_nU: np.ndarray, sp_kick_nV: np.ndarray, sp_kick_nA: np.ndarray,
    sp_snare_aY: np.ndarray, sp_snare_aU: np.ndarray, sp_snare_aV: np.ndarray, sp_snare_aA: np.ndarray,
    sp_snare_nY: np.ndarray, sp_snare_nU: np.ndarray, sp_snare_nV: np.ndarray, sp_snare_nA: np.ndarray,
    sp_hat_aY: np.ndarray, sp_hat_aU: np.ndarray, sp_hat_aV: np.ndarray, sp_hat_aA: np.ndarray,
    sp_hat_nY: np.ndarray, sp_hat_nU: np.ndarray, sp_hat_nV: np.ndarray, sp_hat_nA: np.ndarray,
    sp_triY: np.ndarray, sp_triU: np.ndarray, sp_triV: np.ndarray, sp_triA: np.ndarray,
    sp_dot0Y: np.ndarray, sp_dot0U: np.ndarray, sp_dot0V: np.ndarray, sp_dot0A: np.ndarray,
    sp_dot1Y: np.ndarray, sp_dot1U: np.ndarray, sp_dot1V: np.ndarray, sp_dot1A: np.ndarray,
    sp_dot2Y: np.ndarray, sp_dot2U: np.ndarray, sp_dot2V: np.ndarray, sp_dot2A: np.ndarray,
    sp_kgY: np.ndarray, sp_kgU: np.ndarray, sp_kgV: np.ndarray, sp_kgA: np.ndarray,
) -> None:
    h, w = Y.shape
    Y[:, :] = roomY
    UV[:, :] = roomUV

    span = 2.0 * bar_seconds
    track_w = right - left
    v_rush = 1.45 if expanded else 2.30

    # 1. Top-left beat-pulse bar (4 pills)
    seg_w = int(round(24.0 * u))
    seg_h = max(2, int(round(4.6 * u)))
    seg_gap = int(round(8.0 * u))
    seg_y = int(round(82.0 * u))
    for b in range(1, meter + 1):
        sx = int(round(key_left)) + (b - 1) * (seg_w + seg_gap)
        is_now = (b == cur_beat)
        if is_now:
            glow = (1.0 - beat_phase) ** 1.45
            if b == 1:
                cy_p, cu_p, cv_p = 152, 108, 178
            else:
                cy_p, cu_p, cv_p = 228, 106, 141
            if glow > 0.08:
                _fill_rect_nv12(Y, UV, sx - 4, seg_y - 4, sx + seg_w + 4, seg_y + seg_h + 4, cy_p, cu_p, cv_p, int(glow * 70.0), 0, 0, w, h)
            _fill_rect_nv12(Y, UV, sx, seg_y, sx + seg_w, seg_y + seg_h, cy_p, cu_p, cv_p, 255, 0, 0, w, h)
        else:
            if b == 1:
                _fill_rect_nv12(Y, UV, sx, seg_y, sx + seg_w, seg_y + seg_h, 130, 102, 195, 76, 0, 0, w, h)
            else:
                _fill_rect_nv12(Y, UV, sx, seg_y, sx + seg_w, seg_y + seg_h, 243, 122, 134, 56, 0, 0, w, h)

    # 2. Measure bands + beat lines (horizontal in expanded waterfall, vertical in band)
    mx0 = int(round(key_left if expanded else left))
    my0 = int(round(wf_top if expanded else top))
    mx1 = int(round(right))
    my1 = int(round(key_top if expanded else bottom))
    min_start = t - 4.0 * bar_seconds
    n_meas = meas_arr.shape[0]
    # Binary search first measure with end >= min_start
    lo, hi = 0, n_meas
    while lo < hi:
        mid = (lo + hi) >> 1
        if meas_arr[mid, 1] < min_start:
            lo = mid + 1
        else:
            hi = mid
    dash_on_h = max(2, int(round(10.0 * u)))
    dash_off_h = max(2, int(round(8.0 * u)))
    dash_on_b = max(1, int(round(4.0 * u)))
    dash_off_b = max(2, int(round(9.0 * u)))
    for mi in range(lo, n_meas):
        ms = meas_arr[mi, 0]
        me = meas_arr[mi, 1]
        is_even = meas_arr[mi, 2] > 0.5
        if expanded:
            pa = key_top - _distance_v(ms, t, drop, has_drop, is_chorus, v_rush) * wf_speed
            pb = key_top - _distance_v(me, t, drop, has_drop, is_chorus, v_rush) * wf_speed
            if max(pa, pb) < my0:
                break
            if min(pa, pb) > my1:
                continue
            if is_even:
                _fill_rect_nv12(Y, UV, mx0, int(round(min(pa, pb))), mx1, int(round(max(pa, pb))), 246, 124, 131, 14, mx0, my0, mx1, my1)
            for bi in range(meter):
                bt = meas_beats[mi, bi]
                if bt < 0.0:
                    continue
                pos = int(round(pa if bi == 0 else (key_top - _distance_v(bt, t, drop, has_drop, is_chorus, v_rush) * wf_speed)))
                if pos < my0 or pos > my1:
                    continue
                dt_b = abs(t - bt)
                if bi == 0:
                    glint = 0.0 if dt_b >= 0.24 else (1.0 - dt_b / 0.24)
                    glint = glint * glint * (3.0 - 2.0 * glint)
                    _fill_rect_nv12(Y, UV, mx0, pos - 2, mx1, pos + 2, 236, 117, 138, int((0.12 + 0.18 * glint) * 255), mx0, my0, mx1, my1)
                    _fill_rect_nv12(Y, UV, mx0, pos, mx1, pos + 1, 245, 123, 132, int((0.34 + 0.38 * glint) * 255), mx0, my0, mx1, my1)
                else:
                    is_half = (meter == 4 and bi == 2)
                    glint = 0.0 if dt_b >= 0.16 else (1.0 - dt_b / 0.16)
                    glint = glint * glint * (3.0 - 2.0 * glint)
                    ba_i = int(((0.21 if is_half else 0.13) + glint * (0.24 if is_half else 0.18)) * 255)
                    _fill_dashed_line_nv12(
                        Y, UV, False, pos, mx0, mx1,
                        dash_on_h if is_half else dash_on_b,
                        dash_off_h if is_half else dash_off_b,
                        244, 122, 133, ba_i, mx0, my0, mx1, my1,
                    )
        else:
            pa = _project_time_h(ms, t, drop, has_drop, is_chorus, span, receptor_x, track_w)
            pb = _project_time_h(me, t, drop, has_drop, is_chorus, span, receptor_x, track_w)
            if max(pa, pb) < mx0:
                continue
            if min(pa, pb) > mx1:
                break
            if is_even:
                _fill_rect_nv12(Y, UV, int(round(min(pa, pb))), my0, int(round(max(pa, pb))), my1, 246, 124, 131, 14, mx0, my0, mx1, my1)
            for bi in range(meter):
                bt = meas_beats[mi, bi]
                if bt < 0.0:
                    continue
                pos = int(round(pa if bi == 0 else _project_time_h(bt, t, drop, has_drop, is_chorus, span, receptor_x, track_w)))
                if pos < mx0 or pos > mx1:
                    continue
                dt_b = abs(t - bt)
                if bi == 0:
                    glint = 0.0 if dt_b >= 0.24 else (1.0 - dt_b / 0.24)
                    glint = glint * glint * (3.0 - 2.0 * glint)
                    if glint > 0.05:
                        rad_g = max(4, int(round(16.0 * u)))
                        _fill_rect_nv12(Y, UV, pos - rad_g, my0, pos + rad_g, my1, 232, 113, 142, int(glint * 28.0), mx0, my0, mx1, my1)
                    _fill_rect_nv12(Y, UV, pos - 2, my0, pos + 2, my1, 236, 117, 138, int((0.12 + 0.18 * glint) * 255), mx0, my0, mx1, my1)
                    _fill_rect_nv12(Y, UV, pos, my0, pos + 1, my1, 245, 123, 132, int((0.34 + 0.38 * glint) * 255), mx0, my0, mx1, my1)
                else:
                    is_half = (meter == 4 and bi == 2)
                    glint = 0.0 if dt_b >= 0.16 else (1.0 - dt_b / 0.16)
                    glint = glint * glint * (3.0 - 2.0 * glint)
                    ba_i = int(((0.21 if is_half else 0.13) + glint * (0.24 if is_half else 0.18)) * 255)
                    _fill_dashed_line_nv12(
                        Y, UV, True, pos, my0, my1,
                        dash_on_h if is_half else dash_on_b,
                        dash_off_h if is_half else dash_off_b,
                        244, 122, 133, ba_i, mx0, my0, mx1, my1,
                    )

    # 3. 4-lane band mode: continuous legato voice lines + drums + red cursor
    if not expanded:
        cl_x0 = int(round(left))
        cl_x1 = int(round(right))
        rec_xi = int(round(receptor_x))
        out_half = max(3, int(round(8.0 * u)))
        in_half = max(2, int(round(4.8 * u)))
        lit_half = max(3, int(round(6.5 * u)))

        for li in range(3):
            if voice_active[li] == 0:
                continue
            s0 = voice_offs[li]
            s1 = voice_offs[li + 1]
            if s1 <= s0:
                continue
            ry = rows[li]
            cy0 = max(0, int(round(ry - staff_h * 0.68)))
            cy1 = min(h, int(round(ry + staff_h * 0.68)))
            v_lo = voice_low[li]
            v_hi = voice_high[li]
            v_rng = max(1.0, v_hi - v_lo)

            # Binary search first visible note with endTime >= left boundary
            lo, hi = s0, s1
            while lo < hi:
                mid = (lo + hi) >> 1
                if _project_time_h(v_end[mid], t, drop, has_drop, is_chorus, span, receptor_x, track_w) < left - 80.0 * u:
                    lo = mid + 1
                else:
                    hi = mid

            prev_end = -1e9
            prev_y = 0
            sound_y = -1
            sound_end_x = -1
            c_y, c_u, c_v = int(v_yuv[li, 0]), int(v_yuv[li, 1]), int(v_yuv[li, 2])
            d_y, d_u, d_v = int(v_dim_yuv[li, 0]), int(v_dim_yuv[li, 1]), int(v_dim_yuv[li, 2])

            for ni in range(lo, s1):
                ns = v_start[ni]
                ne = v_end[ni]
                x0_f = _project_time_h(ns, t, drop, has_drop, is_chorus, span, receptor_x, track_w)
                if x0_f > right + 80.0 * u:
                    break
                x1_f = _project_time_h(ne, t, drop, has_drop, is_chorus, span, receptor_x, track_w)
                if x1_f < left - 80.0 * u:
                    continue
                norm_m = (v_midi[ni] - v_lo) / v_rng
                if norm_m < 0.0:
                    norm_m = 0.0
                elif norm_m > 1.0:
                    norm_m = 1.0
                ny = int(round(ry + (0.5 - norm_m) * staff_h * 1.06))
                xi0 = int(round(x0_f))
                xi1 = int(round(x1_f))

                # Vertical step connector if gap <= 0.16s
                if prev_end > -1e8 and (ns - prev_end) <= 0.16:
                    ya = prev_y if prev_y < ny else ny
                    yb = ny if prev_y < ny else prev_y
                    _fill_rect_nv12(Y, UV, xi0 - out_half, ya - out_half, xi0 + out_half, yb + out_half, 10, 128, 128, 188, cl_x0, cy0, cl_x1, cy1)
                    if xi0 < rec_xi:
                        _fill_rect_nv12(Y, UV, xi0 - in_half, ya - in_half, xi0 + in_half, yb + in_half, d_y, d_u, d_v, 130, cl_x0, cy0, cl_x1, cy1)
                    else:
                        _fill_rect_nv12(Y, UV, xi0 - in_half, ya - in_half, xi0 + in_half, yb + in_half, c_y, c_u, c_v, 255, cl_x0, cy0, cl_x1, cy1)

                # Dark outline
                _fill_rect_nv12(Y, UV, xi0 - 2, ny - out_half, xi1 + 2, ny + out_half, 10, 128, 128, 188, cl_x0, cy0, cl_x1, cy1)
                # Colored core split cleanly at receptor_x (dimmed left, vibrant right)
                if xi1 <= rec_xi:
                    _fill_rect_nv12(Y, UV, xi0, ny - in_half, xi1, ny + in_half, d_y, d_u, d_v, 128, cl_x0, cy0, cl_x1, cy1)
                elif xi0 >= rec_xi:
                    _fill_rect_nv12(Y, UV, xi0, ny - in_half, xi1, ny + in_half, c_y, c_u, c_v, 255, cl_x0, cy0, cl_x1, cy1)
                else:
                    _fill_rect_nv12(Y, UV, xi0, ny - in_half, rec_xi, ny + in_half, d_y, d_u, d_v, 128, cl_x0, cy0, cl_x1, cy1)
                    _fill_rect_nv12(Y, UV, rec_xi, ny - in_half, xi1, ny + in_half, c_y, c_u, c_v, 255, cl_x0, cy0, cl_x1, cy1)

                if ns <= t and ne > t:
                    sound_y = ny
                    sound_end_x = xi1 if xi1 < cl_x1 else cl_x1
                prev_end = ne
                prev_y = ny

            if sound_y >= 0:
                ly_c, lu_c, lv_c = int(v_lit_yuv[li, 0]), int(v_lit_yuv[li, 1]), int(v_lit_yuv[li, 2])
                _fill_rect_nv12(Y, UV, rec_xi, sound_y - lit_half, sound_end_x, sound_y + lit_half, ly_c, lu_c, lv_c, 255, cl_x0, cy0, cl_x1, cy1)
                if li == 0:
                    dh = sp_dot0Y.shape[0] >> 1
                    _blit_sprite_nv12(Y, UV, rec_xi - dh, sound_y - dh, sp_dot0Y, sp_dot0U, sp_dot0V, sp_dot0A, 255, cl_x0, cy0, cl_x1, cy1)
                elif li == 1:
                    dh = sp_dot1Y.shape[0] >> 1
                    _blit_sprite_nv12(Y, UV, rec_xi - dh, sound_y - dh, sp_dot1Y, sp_dot1U, sp_dot1V, sp_dot1A, 255, cl_x0, cy0, cl_x1, cy1)
                else:
                    dh = sp_dot2Y.shape[0] >> 1
                    _blit_sprite_nv12(Y, UV, rec_xi - dh, sound_y - dh, sp_dot2Y, sp_dot2U, sp_dot2V, sp_dot2A, 255, cl_x0, cy0, cl_x1, cy1)

        # Drums lane
        if drums_active and d_time.shape[0] > 0:
            dy_c = rows[3]
            dcy0 = max(0, int(round(dy_c - 64.0 * u)))
            dcy1 = min(h, int(round(dy_c + 64.0 * u)))
            n_dh = d_time.shape[0]
            lo, hi = 0, n_dh
            while lo < hi:
                mid = (lo + hi) >> 1
                if _project_time_h(d_time[mid], t, drop, has_drop, is_chorus, span, receptor_x, track_w) < left - 40.0 * u:
                    lo = mid + 1
                else:
                    hi = mid
            last_x0 = -1e9
            last_x1 = -1e9
            last_x2 = -1e9
            min_gap0 = 31.0 * u
            min_gap1 = 14.0 * u
            min_gap2 = 14.0 * u
            for di in range(lo, n_dh):
                dt_h = d_time[di]
                xf = _project_time_h(dt_h, t, drop, has_drop, is_chorus, span, receptor_x, track_w)
                if xf > right + 40.0 * u:
                    break
                if xf < left - 40.0 * u:
                    continue
                kind = int(d_kind[di])
                if kind == 0:
                    if xf - last_x0 < min_gap0:
                        continue
                    last_x0 = xf
                    lv = int(round(dy_c + 33.0 * u))
                elif kind == 1:
                    if xf - last_x1 < min_gap1:
                        continue
                    last_x1 = xf
                    lv = int(round(dy_c))
                else:
                    if xf - last_x2 < min_gap2:
                        continue
                    last_x2 = xf
                    lv = int(round(dy_c - 35.0 * u))
                age = t - dt_h
                pulse = (1.0 - age / 0.16) if (age >= 0.0 and age < 0.16) else 0.0
                ga = int((0.38 + 0.62 * pulse) * 255) if age > 0.0 else 255
                acc = int(d_accent[di]) != 0
                xi = int(round(xf))
                if kind == 0:
                    if acc:
                        hw = sp_kick_aY.shape[1] >> 1
                        hh = sp_kick_aY.shape[0] >> 1
                        _blit_sprite_nv12(Y, UV, xi - hw, lv - hh, sp_kick_aY, sp_kick_aU, sp_kick_aV, sp_kick_aA, ga, cl_x0, dcy0, cl_x1, dcy1)
                    else:
                        hw = sp_kick_nY.shape[1] >> 1
                        hh = sp_kick_nY.shape[0] >> 1
                        _blit_sprite_nv12(Y, UV, xi - hw, lv - hh, sp_kick_nY, sp_kick_nU, sp_kick_nV, sp_kick_nA, ga, cl_x0, dcy0, cl_x1, dcy1)
                elif kind == 1:
                    if acc:
                        hw = sp_snare_aY.shape[1] >> 1
                        hh = sp_snare_aY.shape[0] >> 1
                        _blit_sprite_nv12(Y, UV, xi - hw, lv - hh, sp_snare_aY, sp_snare_aU, sp_snare_aV, sp_snare_aA, ga, cl_x0, dcy0, cl_x1, dcy1)
                    else:
                        hw = sp_snare_nY.shape[1] >> 1
                        hh = sp_snare_nY.shape[0] >> 1
                        _blit_sprite_nv12(Y, UV, xi - hw, lv - hh, sp_snare_nY, sp_snare_nU, sp_snare_nV, sp_snare_nA, ga, cl_x0, dcy0, cl_x1, dcy1)
                else:
                    if acc:
                        hw = sp_hat_aY.shape[1] >> 1
                        hh = sp_hat_aY.shape[0] >> 1
                        _blit_sprite_nv12(Y, UV, xi - hw, lv - hh, sp_hat_aY, sp_hat_aU, sp_hat_aV, sp_hat_aA, ga, cl_x0, dcy0, cl_x1, dcy1)
                    else:
                        hw = sp_hat_nY.shape[1] >> 1
                        hh = sp_hat_nY.shape[0] >> 1
                        _blit_sprite_nv12(Y, UV, xi - hw, lv - hh, sp_hat_nY, sp_hat_nU, sp_hat_nV, sp_hat_nA, ga, cl_x0, dcy0, cl_x1, dcy1)

        # Red playhead cursor + soft coral glow + top triangle
        top_i = int(round(top))
        bot_i = int(round(bottom))
        gw = max(4, int(round(10.0 * u)))
        _fill_rect_nv12(Y, UV, rec_xi - gw, top_i, rec_xi + gw, bot_i, 128, 102, 195, 38, 0, 0, w, h)
        _fill_rect_nv12(Y, UV, rec_xi - 4, top_i, rec_xi + 4, bot_i, 128, 102, 195, 72, 0, 0, w, h)
        _fill_rect_nv12(Y, UV, rec_xi - 1, top_i, rec_xi + 2, bot_i, 128, 102, 195, 255, 0, 0, w, h)
        tw_h = sp_triY.shape[1] >> 1
        _blit_sprite_nv12(Y, UV, rec_xi - tw_h, int(round(top - 8.0 * u)), sp_triY, sp_triU, sp_triV, sp_triA, 255, 0, 0, w, h)

    # 4. Waterfall falling bars + lit 61-key piano keyboard
    if has_waterfall:
        held_flag = np.zeros(61, dtype=np.uint8)
        held_yuv = np.zeros((61, 3), dtype=np.uint8)
        n_wf = wf_start.shape[0]
        lo, hi = 0, n_wf
        while lo < hi:
            mid = (lo + hi) >> 1
            if wf_max_end[mid] <= t:
                lo = mid + 1
            else:
                hi = mid

        wf_top_i = int(round(wf_top))
        key_top_i = int(round(key_top))
        fade_span = (66.0 if expanded else 36.0) * u
        for wi in range(lo, n_wf):
            we = wf_end[wi]
            if we <= t:
                continue
            ws = wf_start[wi]
            dist_s = _distance_v(ws, t, drop, has_drop, is_chorus, v_rush)
            if dist_s < 0.0:
                dist_s = 0.0
            bot_f = key_top - dist_s * wf_speed
            if bot_f <= wf_top:
                break
            dist_e = _distance_v(we, t, drop, has_drop, is_chorus, v_rush)
            top_f = key_top - dist_e * wf_speed
            if top_f < wf_top:
                top_f = wf_top
            fade = (bot_f - wf_top) / fade_span
            if fade >= 1.0:
                fade = 1.0
            elif fade <= 0.0:
                continue
            else:
                fade = fade * fade * (3.0 - 2.0 * fade)
            ga = int(fade * 255.0)
            bx0 = int(round(wf_x0[wi]))
            bx1 = int(round(wf_x1[wi]))
            by0 = int(round(top_f))
            by1 = int(round(bot_f))
            if by1 <= by0:
                by1 = by0 + 2
            is_held = ws <= t
            # Crisp dark rim + solid tinted bar body
            _fill_rect_nv12(Y, UV, bx0 - 1, by0 - 1, bx1 + 1, by1 + 1, 9, 128, 128, int(fade * 190.0), 0, wf_top_i, w, key_top_i)
            if is_held:
                cy_b, cu_b, cv_b = int(wf_lit_yuv[wi, 0]), int(wf_lit_yuv[wi, 1]), int(wf_lit_yuv[wi, 2])
            else:
                cy_b, cu_b, cv_b = int(wf_yuv[wi, 0]), int(wf_yuv[wi, 1]), int(wf_yuv[wi, 2])
            _fill_rect_nv12(Y, UV, bx0, by0, bx1, by1, cy_b, cu_b, cv_b, ga, 0, wf_top_i, w, key_top_i)
            bh = by1 - by0
            if bh > 7:
                lip_a = int(fade * (132.0 if is_held else 72.0))
                _fill_rect_nv12(Y, UV, bx0 + 2, by1 - 4, bx1 - 2, by1 - 1, 248, 122, 132, lip_a, 0, wf_top_i, w, key_top_i)
            if expanded and wf_accent[wi] != 0 and bh > 6:
                cap_h = min(6, bh // 2)
                _fill_rect_nv12(Y, UV, bx0 + 1, by1 - cap_h - 1, bx1 - 1, by1 - 1, 128, 102, 195, ga, 0, wf_top_i, w, key_top_i)
            if is_held:
                ki = int(wf_key_idx[wi])
                if 0 <= ki < 61:
                    held_flag[ki] = 1
                    held_yuv[ki, 0] = wf_yuv[wi, 0]
                    held_yuv[ki, 1] = wf_yuv[wi, 1]
                    held_yuv[ki, 2] = wf_yuv[wi, 2]
                    # Soft radial mist key-strike glow halo at keyTop
                    kc = (bx0 + bx1) >> 1
                    kgw = sp_kgY.shape[1] >> 1
                    kgh = sp_kgY.shape[0] >> 1
                    _blit_sprite_nv12(Y, UV, kc - kgw, key_top_i - kgh, sp_kgY, sp_kgU, sp_kgV, sp_kgA, 200, 0, wf_top_i, w, key_top_i + 2)

        # Lit piano keys: white keys -> restore black-key/C-label overlay -> lit black keys
        any_white = False
        kh_w = int(round(key_bottom - key_top))
        kh_b = int(round((key_bottom - key_top) * 0.61))
        for ki in range(61):
            if held_flag[ki] == 0 or k_black[ki] != 0:
                continue
            any_white = True
            x0 = int(k_x0[ki])
            x1 = int(k_x1[ki])
            ky, ku, kv = int(held_yuv[ki, 0]), int(held_yuv[ki, 1]), int(held_yuv[ki, 2])
            _fill_rect_nv12(Y, UV, x0, key_top_i, x1, key_top_i + kh_w - 2, max(0, ky - 8), ku, kv, 255, 0, 0, w, h)
            _fill_rect_nv12(Y, UV, x0, key_top_i, x1, key_top_i + int(kh_w * 0.76), ky, ku, kv, 255, 0, 0, w, h)
            _fill_rect_nv12(Y, UV, x0, key_top_i, x1, key_top_i + 2, 248, 122, 132, 255, 0, 0, w, h)
        if any_white:
            _blit_sprite_nv12(Y, UV, 0, kt0, ktY, ktU, ktV, ktA, 255, 0, 0, w, h)
        for ki in range(61):
            if held_flag[ki] == 0 or k_black[ki] == 0:
                continue
            x0 = int(k_x0[ki])
            x1 = int(k_x1[ki])
            ky, ku, kv = int(held_yuv[ki, 0]), int(held_yuv[ki, 1]), int(held_yuv[ki, 2])
            _fill_rect_nv12(Y, UV, x0, key_top_i, x1, key_top_i + kh_b - 2, max(0, ky - 8), ku, kv, 255, 0, 0, w, h)
            _fill_rect_nv12(Y, UV, x0, key_top_i, x1, key_top_i + int(kh_b * 0.76), ky, ku, kv, 255, 0, 0, w, h)
            _fill_rect_nv12(Y, UV, x0, key_top_i, x1, key_top_i + 2, 248, 122, 132, 255, 0, 0, w, h)


def warmup_numba_kernels() -> None:
    """Touch disk-cached Numba kernels with exact C-contiguous NV12 view signatures so Stage 3 has 0ms JIT."""
    cY = np.zeros((4, 4), dtype=np.uint8)
    cUV = np.zeros((2, 4), dtype=np.uint8)
    _press_vinyl_numba(8, 200.0, 180.0, 160.0, 140.0, 150.0, 160.0, True, np.zeros((4, 4, 3), dtype=np.uint8), 2, 2, 4, 0.0)
    _fill_rect_nv12(cY, cUV, 0, 0, 2, 2, 128, 128, 128, 255, 0, 0, 4, 4)
    _fill_dashed_line_nv12(cY, cUV, True, 0, 0, 4, 2, 2, 128, 128, 128, 128, 0, 0, 4, 4)
    _blit_sprite_nv12(cY, cUV, 0, 0, cY, cY, cY, cY, 255, 0, 0, 4, 4)
    _blit_rotated_vinyl_nv12(cY, cUV, 2.0, 2.0, cY, cY, cY, cY, 0.0, 128)
    _copy_region_nv12(cY, cUV, cY, cUV, 0, 0, 4, 4)
    _precompute_frame_motion(
        1, 0.0, 30.0, False, 0.0,
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.uint8),
        np.zeros((1, 3), dtype=np.float64), np.full((1, 4), -1.0, dtype=np.float64), 4,
    )
    _compose_room_5hz(
        cY, cUV, cY, cUV, cY, cUV,
        False, 2.0, 2.0, 0.0, 128, 0, 0, 4, 4,
        cY, cY, cY, cY, cY, cY, cY, cY, cY, cY, cY, cY,
        cY, cY, cY, cY, cY, cY, cY, cY,
        np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32),
        np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.uint8),
        0.0, 4,
    )
    _render_dynamic_frame_nv12(
        cY, cUV, cY, cUV,
        0.0, 0.0, False, False, 1, 0.0,
        False, 0.5, 0.0, 4.0, 1.0, 0.0, 4.0, 2.0, 3.0, 4.0, 0.0, 1.0, 1.0, 1.0,
        2.0, 4, np.zeros(4, dtype=np.float64),
        np.zeros((0, 3), dtype=np.float64), np.zeros((0, 4), dtype=np.float64),
        np.zeros(3, dtype=np.uint8), np.zeros(4, dtype=np.int32),
        np.zeros(3, dtype=np.float64), np.ones(3, dtype=np.float64),
        np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64),
        np.zeros((3, 3), dtype=np.uint8), np.zeros((3, 3), dtype=np.uint8), np.zeros((3, 3), dtype=np.uint8),
        False, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8),
        False, 100.0,
        np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32),
        np.zeros(0, dtype=np.uint8), np.zeros((0, 3), dtype=np.uint8), np.zeros((0, 3), dtype=np.uint8),
        np.zeros(61, dtype=np.int32), np.zeros(61, dtype=np.int32), np.zeros(61, dtype=np.uint8),
        0, cY, cY, cY, cY,
        cY, cY, cY, cY, cY, cY, cY, cY,
        cY, cY, cY, cY, cY, cY, cY, cY,
        cY, cY, cY, cY, cY, cY, cY, cY,
        cY, cY, cY, cY,
        cY, cY, cY, cY, cY, cY, cY, cY, cY, cY, cY, cY,
        cY, cY, cY, cY,
    )


# ---------------------------------------------------------------------------
# High-level Scene-to-MP4 Native NVENC Renderer
# ---------------------------------------------------------------------------

def render_stage_video_gpu_nvenc(
    *,
    scene: dict[str, Any],
    output_mp4: Path,
    width: int,
    height: int,
    fps: int,
    artwork_data: bytes | None,
    master_audio: Path | None,
    master_gain: float,
    quality: str,
    ffmpeg_exe: str,
    audio_bitrate: str = "192k",
    preencoded_audio_m4a: Path | None = None,
    preencoded_audio_proc: subprocess.Popen | None = None,
    num_workers: int = 12,
) -> dict[str, Any]:
    """Render full Stage MV using 12-thread Numba Direct-NV12 + in-process PyAV h264_nvenc."""
    t0 = time.perf_counter()
    clip_start = float(scene["clipStart"])
    clip_dur = float(scene["clipDuration"])
    total_frames = max(1, int(round(clip_dur * fps)))
    u = min(width / 1920.0, height / 1080.0)
    lanes = list(scene["activeLanes"])
    layout = _editorial_layout(lanes, width, height)
    expanded = bool(layout["expanded"])
    keys = _keyboard_geometry(layout["keyLeft"], layout["keyRight"])
    has_waterfall = any(ln != "drums" for ln in lanes)

    # Decode artwork PIL image once + compute luminance exposure
    art_img: Image.Image | None = None
    art_lum = 0.35
    if artwork_data:
        try:
            art_img = Image.open(io.BytesIO(artwork_data)).convert("RGB")
            s32 = np.asarray(_cover_crop(art_img, 32, 32), dtype=np.float32) / 255.0
            art_lum = float(np.mean(0.2126 * s32[:, :, 0] + 0.7152 * s32[:, :, 1] + 0.0722 * s32[:, :, 2]))
        except Exception:
            art_img = None

    atmo = scene["atmosphere"]
    has_vinyl = bool(atmo.get("vinyl"))
    exposure = _room_exposure(art_lum, art_img is not None, has_vinyl)
    prim_rgb = _hex_to_rgb(atmo["primary"])
    sec_rgb = _hex_to_rgb(atmo["secondary"])

    # Launch audio AAC pre-encode if not already started during Stage 0
    tmp_audio_dir: Path | None = None
    audio_m4a = preencoded_audio_m4a
    audio_proc = preencoded_audio_proc
    if audio_proc is None and (audio_m4a is None or not audio_m4a.is_file()) and master_audio is not None and master_audio.is_file():
        tmp_audio_dir = Path(tempfile.mkdtemp(prefix="musicscope-aac-"))
        audio_m4a = tmp_audio_dir / "audio.m4a"
        fade_out = max(0.0, clip_dur - 0.55)
        af = f"volume={master_gain:.6f},afade=t=in:st=0:d=0.30,afade=t=out:st={fade_out:.3f}:d=0.55"
        audio_proc = subprocess.Popen(
            [
                ffmpeg_exe, "-y", "-loglevel", "error",
                "-ss", f"{clip_start:.6f}", "-t", f"{clip_dur:.6f}", "-threads", "2",
                "-i", str(master_audio), "-af", af,
                "-vn", "-c:a", "aac", "-b:a", audio_bitrate, str(audio_m4a),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    # 1. Bake static assets across 3 parallel threads (vinyl || room+chrome || text/AA sprites!)
    vinyl_diam = max(64, int(round(height * 0.469 * 2.0)))
    chords_raw = scene.get("chords") or []
    lyrics_raw = scene.get("lyricWords") or []
    cues_raw = scene.get("arrangementCues") or []
    coral_rgb = _hex_to_rgb(CORAL_HEX)
    lcoral_rgb = _hex_to_rgb(LIGHT_CORAL_HEX)
    paper_rgb = _hex_to_rgb(PAPER_HEX)
    dark_stroke = (8, 6, 12)
    colors_hex = {
        "vocals": "#F7D69B",
        "harmony": "#F6D294" if expanded else "#F0A88D",
        "bass": "#9BC9E8",
        "drums": PAPER_HEX,
    }

    def _bake_all_sprites() -> tuple[Any, ...]:
        s_kick_a = _bake_circle_sprite(15.2 * u, coral_rgb, lcoral_rgb, 2.0 * u, 255)
        s_kick_n = _bake_circle_sprite(15.2 * u, paper_rgb, dark_stroke, 1.6 * u, 160)
        s_snare_a = _bake_pill_sprite(11.5 * u, 42.0 * u, 4.5 * u, coral_rgb, lcoral_rgb, 2.0 * u, 255)
        s_snare_n = _bake_pill_sprite(11.5 * u, 42.0 * u, 4.5 * u, paper_rgb, dark_stroke, 1.6 * u, 160)
        s_hat_a = _bake_circle_sprite(6.5 * u, coral_rgb, lcoral_rgb, 2.0 * u, 255)
        s_hat_n = _bake_circle_sprite(6.5 * u, _hex_to_rgb("#ebe0cf"), dark_stroke, 1.6 * u, 160)
        s_tri = _bake_triangle_sprite(12.0 * u, coral_rgb)
        s_dot0 = _bake_circle_sprite(7.6 * u, paper_rgb, _hex_to_rgb(colors_hex["vocals"]), 2.4 * u, 255)
        s_dot1 = _bake_circle_sprite(7.6 * u, paper_rgb, _hex_to_rgb(colors_hex["harmony"]), 2.4 * u, 255)
        s_dot2 = _bake_circle_sprite(7.6 * u, paper_rgb, _hex_to_rgb(colors_hex["bass"]), 2.4 * u, 255)

        ch_prev: dict[str, tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float, int, int]] = {}
        ch_act: dict[str, tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float, int, int]] = {}
        ch_spec: dict[str, tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float, int, int]] = {}
        chord_px = (41.0 if expanded else 36.0) * u
        chord_ul_dy = (24.0 if expanded else 22.0) * u
        for ch in chords_raw:
            txt = f"{ch['roman']} · {ch['symbol']}"
            if txt not in ch_prev:
                ch_prev[txt] = _bake_text_sprite(txt, "serif", chord_px, _hex_to_rgb("#D6C9B8"), mist_alpha=0.58, max_w=320.0 * u, u=u)
                ch_act[txt] = _bake_text_sprite(
                    txt, "serif", chord_px, _hex_to_rgb("#FFF6E5"), mist_alpha=0.62,
                    underline_rgb=_hex_to_rgb("#F5CB8E"), underline_dy=chord_ul_dy, underline_h=3.6 * u, max_w=320.0 * u, u=u,
                )
            if (ch.get("isBorrowed") or ch.get("isPivot")) and txt not in ch_spec:
                ch_spec[txt] = _bake_text_sprite(
                    txt, "serif", chord_px, lcoral_rgb, mist_alpha=0.62,
                    underline_rgb=coral_rgb, underline_dy=chord_ul_dy, underline_h=3.6 * u, max_w=320.0 * u, u=u,
                )

        ly_up: dict[str, tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float, int, int]] = {}
        ly_act: dict[str, tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float, int, int]] = {}
        lyric_px = 46.0 * u
        lyric_max_w = (layout["right"] - (layout["receptorX"] + 17.0 * u)) * 0.90
        if not expanded and "vocals" in lanes:
            for lw_item in lyrics_raw:
                wt = str(lw_item["text"])
                if wt not in ly_up:
                    ly_up[wt] = _bake_text_sprite(wt, "sans_bold", lyric_px, _hex_to_rgb("#f4e8d9"), mist_rgb=(15, 10, 13), mist_alpha=0.57, max_w=lyric_max_w, u=u)
                    ly_act[wt] = _bake_text_sprite(wt, "sans_bold", lyric_px, _hex_to_rgb("#ffdf9e"), mist_rgb=(15, 10, 13), mist_alpha=0.57, max_w=lyric_max_w, u=u)

        cu_sp: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for c_item in cues_raw:
            clbl = str(c_item["label"])
            if clbl not in cu_sp:
                cu_sp[clbl] = _bake_intertitle_sprite(clbl, width, u)

        return (
            s_kick_a, s_kick_n, s_snare_a, s_snare_n, s_hat_a, s_hat_n, s_tri,
            s_dot0, s_dot1, s_dot2, ch_prev, ch_act, ch_spec, ly_up, ly_act, cu_sp,
        )

    with ThreadPoolExecutor(max_workers=3) as bake_pool:
        fut_vinyl = bake_pool.submit(_press_vinyl_record, vinyl_diam, prim_rgb, sec_rgb, art_img, exposure) if has_vinyl else None
        fut_sprites = bake_pool.submit(_bake_all_sprites)
        baseY, baseUV = _bake_room_base(width, height, atmo, art_img, exposure)
        cY, cU, cV, cA, ktY, ktU, ktV, ktA = _bake_static_chrome(width, height, scene, layout, keys)
        if fut_vinyl is not None:
            vY, vU, vV, vA, shY, shU, shV, shA = fut_vinyl.result()
        else:
            z1 = np.zeros((2, 2), dtype=np.uint8)
            vY = vU = vV = vA = shY = shU = shV = shA = z1
        (
            sp_kick_a, sp_kick_n, sp_snare_a, sp_snare_n, sp_hat_a, sp_hat_n, sp_tri,
            sp_dot0, sp_dot1, sp_dot2, chord_sprites_prev, chord_sprites_act, chord_sprites_spec,
            lyric_sprites_up, lyric_sprites_act, cue_sprites,
        ) = fut_sprites.result()

    kt0 = max(0, int(math.floor(layout["keyTop"])) - 2)
    vcx = width * 0.754
    vcy = height * 0.512
    # Pre-composite base + 0 Hz static chrome ONCE; only the vinyl bounding box needs re-compositing at 4 Hz.
    staticY = baseY.copy()
    staticUV = baseUV.copy()
    _blit_sprite_nv12(staticY, staticUV, 0, 0, cY, cU, cV, cA, 255, 0, 0, width, height)
    if has_vinyl:
        v_half = vinyl_diam * 0.5 + 2.0
        vx0 = max(0, int(math.floor(vcx - v_half)) & ~1)
        vy0 = max(0, int(math.floor(vcy - v_half)) & ~1)
        vx1 = min(width, (int(math.ceil(vcx + v_half)) + 1) & ~1)
        vy1 = min(height, (int(math.ceil(vcy + v_half)) + 1) & ~1)
        vcY = np.ascontiguousarray(cY[vy0:vy1, vx0:vx1])
        vcU = np.ascontiguousarray(cU[vy0:vy1, vx0:vx1])
        vcV = np.ascontiguousarray(cV[vy0:vy1, vx0:vx1])
        vcA = np.ascontiguousarray(cA[vy0:vy1, vx0:vx1])
    else:
        vx0 = vy0 = vx1 = vy1 = 0
        vcY = vcU = vcV = vcA = np.zeros((2, 2), dtype=np.uint8)
    del cY, cU, cV, cA

    # Dust mote tables (48 motes) + soft AA radial bokeh sprites
    mote_seed = np.array([36.3 * i + 0.71 for i in range(48)], dtype=np.float32)
    mote_depth = np.array([_pseudo_random(float(s)) for s in mote_seed], dtype=np.float32)
    mote_y0 = np.array([_pseudo_random(float(s) + 5.0) for s in mote_seed], dtype=np.float32)
    mote_is_sec = np.array([1 if i % 4 == 0 else 0 for i in range(48)], dtype=np.uint8)
    m_rad = max(3.0, 4.8 * u)
    sp_mote0 = _bake_mist_sprite(m_rad, m_rad, _hex_to_rgb("#ffcb87"), 0.88)
    sp_mote1 = _bake_mist_sprite(m_rad, m_rad, sec_rgb, 0.88)
    sp_kg = _bake_mist_sprite(max(10.0, 26.0 * u), max(8.0, 18.0 * u), _hex_to_rgb("#ffe2b0"), 0.34)

    # 2. Pack scene arrays for zero-Python-overhead Numba inner loop
    meter = max(1, int(round(scene.get("meter") or 4)))
    bar_seconds = float(scene.get("barSeconds") or 2.0)
    beats_all = [float(b) for b in (scene.get("beats") or [])]
    measures_raw = scene.get("measures") or []
    meas_arr = np.zeros((len(measures_raw), 3), dtype=np.float64)
    meas_beats = np.full((len(measures_raw), meter), -1.0, dtype=np.float64)

    def _nearest_beat(target: float) -> float | None:
        if not beats_all:
            return None
        lo_b, hi_b = 0, len(beats_all)
        while lo_b < hi_b:
            mid = (lo_b + hi_b) >> 1
            if beats_all[mid] <= target:
                lo_b = mid + 1
            else:
                hi_b = mid
        before = beats_all[lo_b - 1] if lo_b > 0 else None
        after = beats_all[lo_b] if lo_b < len(beats_all) else None
        if before is None:
            return after
        if after is None:
            return before
        return before if abs(target - before) <= abs(after - target) else after

    for mi, m in enumerate(measures_raw):
        ms, me = float(m["start"]), float(m["end"])
        meas_arr[mi, 0] = ms
        meas_arr[mi, 1] = me
        meas_arr[mi, 2] = 1.0 if m.get("even") else 0.0
        span_m = max(0.05, me - ms)
        step_m = span_m / meter
        tol_m = max(0.025, min(0.18, step_m * 0.38))
        anchors = [ms]
        for k_b in range(1, meter):
            tgt = ms + step_m * k_b
            nb_t = _nearest_beat(tgt)
            min_t = anchors[-1] + step_m * 0.28
            max_t = me - step_m * (meter - k_b) * 0.28
            if nb_t is not None and min_t <= nb_t <= max_t and abs(nb_t - tgt) <= tol_m:
                anchors.append(nb_t)
            else:
                anchors.append(tgt)
        for bi, bt in enumerate(anchors[:meter]):
            meas_beats[mi, bi] = bt

    # Voice steps arrays
    score = scene.get("score") or {}
    voices_map = score.get("voices") or {}
    voice_active = np.array([1 if ln in lanes else 0 for ln in VOICES], dtype=np.uint8)
    voice_offs = np.zeros(4, dtype=np.int32)
    voice_low = np.zeros(3, dtype=np.float64)
    voice_high = np.zeros(3, dtype=np.float64)
    vs_list: list[float] = []
    ve_list: list[float] = []
    vm_list: list[float] = []
    for li, ln in enumerate(VOICES):
        vobj = voices_map.get(ln) or {}
        voice_low[li] = float(vobj.get("low", 48.0))
        voice_high[li] = float(vobj.get("high", 72.0))
        steps = vobj.get("steps") or []
        for st in steps:
            vs_list.append(float(st["startTime"]))
            ve_list.append(float(st["endTime"]))
            vm_list.append(float(st["midi"]))
        voice_offs[li + 1] = len(vs_list)
    v_start = np.array(vs_list, dtype=np.float64)
    v_end = np.array(ve_list, dtype=np.float64)
    v_midi = np.array(vm_list, dtype=np.float64)

    v_yuv = np.zeros((3, 3), dtype=np.uint8)
    v_dim_yuv = np.zeros((3, 3), dtype=np.uint8)
    v_lit_yuv = np.zeros((3, 3), dtype=np.uint8)
    for li, ln in enumerate(VOICES):
        rgb = _hex_to_rgb(colors_hex[ln])
        v_yuv[li] = _rgb_to_yuv_bt601(*rgb)
        v_dim_yuv[li] = _rgb_to_yuv_bt601(*rgb)
        v_lit_yuv[li] = _rgb_to_yuv_bt601(*_tint_rgb(rgb, paper_rgb, 0.70))

    # Drum groove hits
    grooves_raw = scene.get("grooves") or []
    dt_list: list[float] = []
    dk_list: list[int] = []
    da_list: list[int] = []
    kind_map = {"kick": 0, "snare": 1, "hi_hat": 2}
    for gbar in grooves_raw:
        for hit in (gbar.get("hits") or []):
            dt_list.append(float(hit["time"]))
            dk_list.append(kind_map.get(str(hit.get("kind")), 2))
            da_list.append(1 if hit.get("accent") else 0)
    if dt_list:
        order_d = np.argsort(dt_list)
        d_time = np.array(dt_list, dtype=np.float64)[order_d]
        d_kind = np.array(dk_list, dtype=np.uint8)[order_d]
        d_accent = np.array(da_list, dtype=np.uint8)[order_d]
    else:
        d_time = np.zeros(0, dtype=np.float64)
        d_kind = np.zeros(0, dtype=np.uint8)
        d_accent = np.zeros(0, dtype=np.uint8)

    # Waterfall note arrays (pre-assign non-overlapping horizontal channels!)
    notes_raw = score.get("notes") or []
    white_unit = keys[0]["width"]

    def _kb_pitch(note: dict[str, Any]) -> int:
        ln = str(note["lane"])
        off = int((voices_map.get(ln) or {}).get("keyboardOffset", 0))
        m = int(round(float(note["midi"]))) + off
        while m < 36:
            m += 12
        while m > 96:
            m -= 12
        return m

    # Group unisons across overlapping notes on the same key (non-expanded band mode)
    unison_lanes: dict[int, list[str]] = {}
    if not expanded:
        groups: dict[int, tuple[list[int], float]] = {}
        for idx_n, nt in enumerate(notes_raw):
            if nt["lane"] not in lanes:
                continue
            p = _kb_pitch(nt)
            g = groups.get(p)
            if g is None or float(nt["startTime"]) >= g[1]:
                if g is not None and len(g[0]) >= 2:
                    parts = [ln for ln in VOICES if any(notes_raw[j]["lane"] == ln for j in g[0])]
                    for j in g[0]:
                        unison_lanes[j] = parts
                groups[p] = ([idx_n], float(nt["endTime"]))
            else:
                g[0].append(idx_n)
                groups[p] = (g[0], max(g[1], float(nt["endTime"])))
        for g_ids, _ in groups.values():
            if len(g_ids) >= 2:
                parts = [ln for ln in VOICES if any(notes_raw[j]["lane"] == ln for j in g_ids)]
                for j in g_ids:
                    unison_lanes[j] = parts

    wf_items: list[tuple[float, float, int, float, float, int, tuple[int, int, int], tuple[int, int, int]]] = []
    for idx_n, nt in enumerate(notes_raw):
        ln = str(nt["lane"])
        if ln not in lanes:
            continue
        midi_k = _kb_pitch(nt)
        k_idx = midi_k - 36
        ch_left, ch_w = _waterfall_key_channel(keys[k_idx], white_unit)
        parts = [ln] if expanded else unison_lanes.get(idx_n, [ln])
        sub_w = ch_w / max(1, len(parts))
        p_idx = parts.index(ln) if ln in parts else 0
        bx0 = ch_left + sub_w * p_idx + 0.9 * u
        bx1 = bx0 + max(3.0 * u, sub_w - 1.8 * u)
        itag = nt.get("instrumentTag")
        c_hex = EXPANDED_INSTRUMENT_COLORS.get(itag, colors_hex[ln]) if (expanded and itag) else colors_hex[ln]
        rgb = _hex_to_rgb(c_hex)
        wf_items.append((
            float(nt["startTime"]), float(nt["endTime"]), k_idx, bx0, bx1,
            1 if nt.get("accent") else 0,
            _rgb_to_yuv_bt601(*rgb),
            _rgb_to_yuv_bt601(*_tint_rgb(rgb, paper_rgb, 0.24)),
        ))

    n_wf = len(wf_items)
    wf_start = np.array([it[0] for it in wf_items], dtype=np.float64)
    wf_end = np.array([it[1] for it in wf_items], dtype=np.float64)
    wf_max_end = np.maximum.accumulate(wf_end) if n_wf else np.zeros(0, dtype=np.float64)
    wf_key_idx = np.array([it[2] for it in wf_items], dtype=np.int32)
    wf_x0 = np.array([it[3] for it in wf_items], dtype=np.float32)
    wf_x1 = np.array([it[4] for it in wf_items], dtype=np.float32)
    wf_accent = np.array([it[5] for it in wf_items], dtype=np.uint8)
    wf_yuv = np.array([it[6] for it in wf_items], dtype=np.uint8).reshape(n_wf, 3)
    wf_lit_yuv = np.array([it[7] for it in wf_items], dtype=np.uint8).reshape(n_wf, 3)

    gap_k = 1.65 * u
    k_x0 = np.array([int(round(k["center"] - k["width"] / 2 + gap_k / 2)) for k in keys], dtype=np.int32)
    k_x1 = np.array([int(round(k["center"] + k["width"] / 2 - gap_k / 2)) for k in keys], dtype=np.int32)
    k_black = np.array([1 if k["black"] else 0 for k in keys], dtype=np.uint8)
    rows_arr = np.array(layout["rows"], dtype=np.float64)
    wf_speed = (layout["keyTop"] - layout["waterfallTop"]) / (3.2 if expanded else 2.10)

    # Precompute per-frame motion table in <0.5ms via Numba + flat pre-resolved chord/lyric/cue tables
    drop_times_arr = np.array([float(d) for d in (scene.get("dropTimes") or [])], dtype=np.float64)
    showcase_drop = scene.get("showcaseDrop")
    sections = scene.get("sections") or []
    sec_starts = np.array([float(s.get("startTime", 0.0)) for s in sections], dtype=np.float64)
    sec_ends = np.array([float(s.get("endTime", 0.0)) for s in sections], dtype=np.float64)
    sec_chorus = np.array([1 if s.get("kind") == "chorus" else 0 for s in sections], dtype=np.uint8)
    fm_drop, fm_has_drop, fm_chorus, fm_beat, fm_phase = _precompute_frame_motion(
        total_frames, clip_start, float(fps),
        showcase_drop is not None, float(showcase_drop) if showcase_drop is not None else 0.0,
        drop_times_arr, sec_starts, sec_ends, sec_chorus, meas_arr, meas_beats, meter,
    )

    # Pre-resolve chord, lyric, and cue sprite entries into flat tuples (zero string/dict work per frame!)
    chord_starts_arr = [float(ch["startTime"]) for ch in chords_raw]
    chord_ends_arr = [float(ch["endTime"]) for ch in chords_raw]
    chord_prev_list = [chord_sprites_prev[f"{ch['roman']} · {ch['symbol']}"] for ch in chords_raw]
    chord_act_list = [
        chord_sprites_spec[f"{ch['roman']} · {ch['symbol']}"] if (ch.get("isBorrowed") or ch.get("isPivot"))
        else chord_sprites_act[f"{ch['roman']} · {ch['symbol']}"]
        for ch in chords_raw
    ]
    lyric_starts_arr = [float(lw["startTime"]) for lw in lyrics_raw]
    lyric_ends_arr = [float(lw["endTime"]) for lw in lyrics_raw]
    lyric_up_list = [lyric_sprites_up[str(lw["text"])] for lw in lyrics_raw] if (not expanded and "vocals" in lanes) else []
    lyric_act_list = [lyric_sprites_act[str(lw["text"])] for lw in lyrics_raw] if (not expanded and "vocals" in lanes) else []
    cue_times = [float(c["time"]) for c in cues_raw]
    cue_sp_list = [cue_sprites[str(c["label"])] for c in cues_raw]
    vinyl_alpha_base = int(round(_clamp(exposure["vinylAlpha"] + 0.015, 0.21, 0.42) * 255.0))
    key_top_i_global = int(round(layout["keyTop"])) if has_waterfall else height

    # 3. Overlapped 12-thread Numba Direct-NV12 rendering + PyAV h264_nvenc direct MP4 mux
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(output_mp4), mode="w", options={"movflags": "+faststart"})
    vstream = container.add_stream("h264_nvenc", rate=fps)
    vstream.width = width
    vstream.height = height
    vstream.pix_fmt = "nv12"
    vstream.bit_rate = 0
    vstream.options = {
        "preset": "p1",
        "tune": "ull",
        "rc": "constqp",
        "qp": NVENC_QP.get(quality, "26"),
        "bf": "0",
        "g": str(max(fps * 2, fps * 8)),
    }

    in_audio_container = None
    in_audio_stream = None
    out_audio_stream = None
    # Non-blocking check: if Stage 0 AAC pre-encode already finished, mux directly in-process (0.02s).
    # Otherwise never stall NVENC — let AAC finish in parallel with the 3s video render and fast-remux after.
    if audio_m4a is not None and (audio_proc is None or audio_proc.poll() == 0) and audio_m4a.is_file():
        try:
            in_audio_container = av.open(str(audio_m4a), mode="r")
            in_audio_stream = in_audio_container.streams.audio[0]
            out_audio_stream = container.add_stream_from_template(in_audio_stream)
        except Exception:
            if in_audio_container is not None:
                in_audio_container.close()
            in_audio_container = None
            in_audio_stream = None
            out_audio_stream = None

    # Pre-allocate reusable av.VideoFrame ring slots (multiple of step_5hz) for zero-copy NVENC streaming!
    step_5hz = max(1, int(round(fps * 0.20)))
    pool_sz = max(72, (num_workers + 4) * step_5hz)
    free_q: queue.Queue[int] = queue.Queue()
    ready_q: queue.Queue[tuple[int, list[int]] | None] = queue.Queue()
    slots: list[tuple[av.VideoFrame, np.ndarray, np.ndarray]] = []
    for s_idx in range(pool_sz):
        vf = av.VideoFrame(width, height, "nv12")
        yv = np.frombuffer(vf.planes[0], dtype=np.uint8).reshape(height, vf.planes[0].line_size)[:, :width]
        uvv = np.frombuffer(vf.planes[1], dtype=np.uint8).reshape(height // 2, vf.planes[1].line_size)[:, :width]
        slots.append((vf, yv, uvv))
        free_q.put(s_idx)

    # Thread-local 5 Hz room_bg buffer (1 per worker thread -> ~16 MB RAM total!)
    tls = threading.local()
    rec_x = layout["receptorX"]
    track_w = layout["right"] - layout["left"]
    span_h = 2.0 * bar_seconds
    chord_origin = (layout["keyLeft"] + (layout["right"] - layout["keyLeft"]) * 0.25) if expanded else (rec_x + 17.0 * u)
    chord_limit = (layout["right"] - (layout["right"] - layout["keyLeft"]) * 0.16) if expanded else layout["right"]
    chord_y_i = int(round(layout["chordY"]))
    lyric_origin = rec_x + 17.0 * u
    lyric_y_i = int(round(layout["lyricY"]))
    lyric_ul_y0 = int(round(layout["lyricY"] + 30.0 * u))
    lyric_ul_y1 = lyric_ul_y0 + max(2, int(round(3.5 * u)))
    r_lim = layout["right"]
    gold_yuv = _hex_to_yuv("#f5cc8b")
    drums_on = "drums" in lanes
    harmony_on = "harmony" in lanes and len(chords_raw) > 0
    vocals_on = (not expanded) and ("vocals" in lanes) and len(lyrics_raw) > 0
    n_chords = len(chords_raw)
    n_lyrics = len(lyrics_raw)
    n_cues = len(cue_times)

    def _render_bucket_chunk(b0: int, s_ids: list[int]) -> tuple[int, list[int]]:
        """Compose 5 Hz room backdrop ONCE, then render all contiguous frames in this 5 Hz bucket."""
        if not hasattr(tls, "roomY"):
            tls.roomY = np.empty((height, width), dtype=np.uint8)
            tls.roomUV = np.empty((height // 2, width), dtype=np.uint8)
        t_b = clip_start + b0 / fps
        angle = t_b * TAU / 90.0 - 0.25
        _compose_room_5hz(
            tls.roomY, tls.roomUV, staticY, staticUV, baseY, baseUV,
            has_vinyl, vcx, vcy, angle, vinyl_alpha_base,
            vx0, vy0, vx1, vy1,
            vY, vU, vV, vA, shY, shU, shV, shA, vcY, vcU, vcV, vcA,
            sp_mote0[0], sp_mote0[1], sp_mote0[2], sp_mote0[3],
            sp_mote1[0], sp_mote1[1], sp_mote1[2], sp_mote1[3],
            mote_seed, mote_y0, mote_depth, mote_is_sec,
            t_b, key_top_i_global,
        )
        rY = tls.roomY
        rUV = tls.roomUV
        for off_i, slot_id in enumerate(s_ids):
            fi = b0 + off_i
            _, yv, uvv = slots[slot_id]
            t = clip_start + fi / fps
            drp = float(fm_drop[fi])
            has_d = bool(fm_has_drop[fi])
            is_ch = bool(fm_chorus[fi])
            cur_b = int(fm_beat[fi])
            b_phase = float(fm_phase[fi])

            _render_dynamic_frame_nv12(
                yv, uvv, rY, rUV,
                t, drp, has_d, is_ch, cur_b, b_phase,
                expanded, u, layout["left"], layout["right"], rec_x,
                layout["top"], layout["bottom"], layout["waterfallTop"], layout["keyTop"], layout["keyBottom"],
                layout["keyLeft"], layout["staffHeight"], layout["chordY"], layout["lyricY"],
                bar_seconds, meter, rows_arr,
                meas_arr, meas_beats,
                voice_active, voice_offs, voice_low, voice_high,
                v_start, v_end, v_midi, v_yuv, v_dim_yuv, v_lit_yuv,
                drums_on, d_time, d_kind, d_accent,
                has_waterfall, wf_speed,
                wf_start, wf_end, wf_max_end, wf_key_idx, wf_x0, wf_x1, wf_accent, wf_yuv, wf_lit_yuv,
                k_x0, k_x1, k_black, kt0, ktY, ktU, ktV, ktA,
                sp_kick_a[0], sp_kick_a[1], sp_kick_a[2], sp_kick_a[3],
                sp_kick_n[0], sp_kick_n[1], sp_kick_n[2], sp_kick_n[3],
                sp_snare_a[0], sp_snare_a[1], sp_snare_a[2], sp_snare_a[3],
                sp_snare_n[0], sp_snare_n[1], sp_snare_n[2], sp_snare_n[3],
                sp_hat_a[0], sp_hat_a[1], sp_hat_a[2], sp_hat_a[3],
                sp_hat_n[0], sp_hat_n[1], sp_hat_n[2], sp_hat_n[3],
                sp_tri[0], sp_tri[1], sp_tri[2], sp_tri[3],
                sp_dot0[0], sp_dot0[1], sp_dot0[2], sp_dot0[3],
                sp_dot1[0], sp_dot1[1], sp_dot1[2], sp_dot1[3],
                sp_dot2[0], sp_dot2[1], sp_dot2[2], sp_dot2[3],
                sp_kg[0], sp_kg[1], sp_kg[2], sp_kg[3],
            )

            # Overlay Chord Rail sprites (only 2-5 visible per frame)
            if harmony_on:
                lo_c, hi_c = 0, n_chords
                while lo_c < hi_c:
                    mid = (lo_c + hi_c) >> 1
                    if chord_ends_arr[mid] <= t:
                        lo_c = mid + 1
                    else:
                        hi_c = mid
                cur_x = chord_origin
                for ci in range(lo_c, n_chords):
                    if t >= chord_ends_arr[ci]:
                        continue
                    cs = chord_starts_arr[ci]
                    if t < cs:
                        sp_planes, sp_w, ox, oy = chord_prev_list[ci]
                        base_a = 0.52
                    else:
                        sp_planes, sp_w, ox, oy = chord_act_list[ci]
                        base_a = 1.0
                    px_ch = _project_time_h(cs, t, drp, has_d, is_ch, span_h, rec_x, track_w)
                    x_ch = max(cur_x, chord_origin + max(0.0, px_ch - rec_x) * (0.61 if expanded else 1.0))
                    if x_ch + sp_w > chord_limit:
                        break
                    a_ch = base_a * _smooth((chord_limit - x_ch - sp_w) / (60.0 * u))
                    cur_x = x_ch + sp_w + 47.0 * u
                    if a_ch < 0.02:
                        continue
                    _blit_sprite_nv12(
                        yv, uvv, int(round(x_ch)) - ox, chord_y_i - oy,
                        sp_planes[0], sp_planes[1], sp_planes[2], sp_planes[3],
                        int(a_ch * 255.0), 0, 0, width, height,
                    )

            # Overlay Sung Lyrics sprites (only 2-8 visible per frame)
            if vocals_on:
                lo_l, hi_l = 0, n_lyrics
                while lo_l < hi_l:
                    mid = (lo_l + hi_l) >> 1
                    if lyric_ends_arr[mid] <= t - 0.18:
                        lo_l = mid + 1
                    else:
                        hi_l = mid
                vis_idx: list[int] = []
                for li_w in range(lo_l, n_lyrics):
                    ws_i = lyric_starts_arr[li_w]
                    if ws_i >= t + 3.35:
                        break
                    if lyric_ends_arr[li_w] > t - 0.18:
                        if vis_idx and ws_i - lyric_ends_arr[vis_idx[-1]] > 0.4:
                            break
                        vis_idx.append(li_w)
                cur_lx = lyric_origin
                n_vis = len(vis_idx)
                for k_v in range(n_vis):
                    wi = vis_idx[k_v]
                    ws = lyric_starts_arr[wi]
                    we = lyric_ends_arr[wi]
                    is_act = ws <= t <= we
                    sp_planes, sp_w, ox, oy = lyric_act_list[wi] if is_act else lyric_up_list[wi]
                    until_next = (lyric_starts_arr[vis_idx[k_v + 1]] - t) if (k_v + 1 < n_vis) else 1e9
                    rel = min(until_next, we - t + 0.18)
                    hold = _smooth(rel / min(0.21, max(0.07, we - ws)))
                    enter = _smooth((t + 3.35 - ws) / 0.38)
                    lx = max(cur_lx, lyric_origin + max(0.0, ws - t) * 89.0 * u)
                    la = _smooth(2.0 * hold - 1.0) * enter * _smooth((r_lim - lx - sp_w) / (30.0 * u))
                    cur_lx = lx + (sp_w + 21.0 * u) * _smooth(hold * 2.0)
                    if la <= 0.02:
                        continue
                    _blit_sprite_nv12(
                        yv, uvv, int(round(lx)) - ox, lyric_y_i - oy,
                        sp_planes[0], sp_planes[1], sp_planes[2], sp_planes[3],
                        int(la * 255.0), 0, 0, width, height,
                    )
                    if is_act:
                        prog = _clamp((t - ws) / max(0.06, we - ws), 0.0, 1.0)
                        ux0 = int(round(lx))
                        ux1 = int(round(lx + sp_w * prog))
                        _fill_rect_nv12(yv, uvv, ux0, lyric_ul_y0, ux1, lyric_ul_y1, gold_yuv[0], gold_yuv[1], gold_yuv[2], int(la * 255.0), 0, 0, width, height)

            # Overlay transient top-center intertitle cue
            if n_cues > 0:
                lo_q, hi_q = 0, n_cues
                while lo_q < hi_q:
                    mid = (lo_q + hi_q) >> 1
                    if cue_times[mid] <= t:
                        lo_q = mid + 1
                    else:
                        hi_q = mid
                qi = lo_q - 1
                if qi >= 0:
                    age_q = t - cue_times[qi]
                    dur_q = 2.25
                    if qi + 1 < n_cues:
                        dur_q = min(dur_q, cue_times[qi + 1] - cue_times[qi])
                    if 0.0 < age_q < dur_q:
                        qa = _smooth(min(age_q / 0.25, (dur_q - age_q) / 0.46))
                        if qa > 0.02:
                            csp = cue_sp_list[qi]
                            cx_q = (width - csp[0].shape[1]) // 2
                            cy_q = int(round(48.0 * u + 6.0 * (1.0 - qa) * u)) - (csp[0].shape[0] // 2)
                            _blit_sprite_nv12(yv, uvv, cx_q, cy_q, csp[0], csp[1], csp[2], csp[3], int(qa * 255.0), 0, 0, width, height)
        return b0, s_ids

    prod_err: list[BaseException] = []
    max_inflight = max(num_workers + 2, (pool_sz // step_5hz) - 1)

    def _producer() -> None:
        from collections import deque
        inflight: deque = deque()
        try:
            with ThreadPoolExecutor(max_workers=max(2, num_workers)) as pool:
                for b0 in range(0, total_frames, step_5hz):
                    b1 = min(total_frames, b0 + step_5hz)
                    # Drain any already-completed front chunks immediately so NVENC starts at ~2ms!
                    while inflight and inflight[0].done():
                        ready_q.put(inflight.popleft().result())
                    while len(inflight) >= max_inflight:
                        ready_q.put(inflight.popleft().result())
                    s_ids = [free_q.get() for _ in range(b1 - b0)]
                    inflight.append(pool.submit(_render_bucket_chunk, b0, s_ids))
                while inflight:
                    ready_q.put(inflight.popleft().result())
        except BaseException as exc:
            prod_err.append(exc)
        finally:
            ready_q.put(None)

    pt = threading.Thread(target=_producer, daemon=True)
    pt.start()
    try:
        while True:
            item = ready_q.get()
            if item is None:
                break
            b0, s_ids = item
            for off_i, sid in enumerate(s_ids):
                vf = slots[sid][0]
                vf.pts = b0 + off_i
                for pkt in vstream.encode(vf):
                    container.mux(pkt)
                free_q.put(sid)
        for pkt in vstream.encode(None):
            container.mux(pkt)
        if in_audio_container is not None and in_audio_stream is not None and out_audio_stream is not None:
            for apkt in in_audio_container.demux(in_audio_stream):
                if apkt.dts is None:
                    continue
                apkt.stream = out_audio_stream
                container.mux(apkt)
    finally:
        pt.join(timeout=10.0)
        if in_audio_container is not None:
            in_audio_container.close()
        container.close()

    if prod_err:
        raise prod_err[0]

    # Fallback audio mux only if audio pre-encode wasn't ready when container opened
    if out_audio_stream is None and audio_proc is not None and audio_m4a is not None:
        audio_proc.communicate(timeout=120)
        if audio_proc.returncode == 0 and audio_m4a.is_file():
            tmp_vid = output_mp4.with_suffix(".vidonly.mp4")
            os.replace(output_mp4, tmp_vid)
            try:
                mux = subprocess.run(
                    [
                        ffmpeg_exe, "-y", "-loglevel", "error",
                        "-i", str(tmp_vid), "-i", str(audio_m4a),
                        "-c:v", "copy", "-c:a", "copy", "-movflags", "+faststart", str(output_mp4),
                    ],
                    capture_output=True, timeout=120, check=False,
                )
                if mux.returncode != 0:
                    raise RuntimeError(f"FFmpeg audio mux failed: {mux.stderr.decode('utf-8', errors='replace')}")
            finally:
                tmp_vid.unlink(missing_ok=True)

    if tmp_audio_dir is not None:
        shutil.rmtree(tmp_audio_dir, ignore_errors=True)

    elapsed = time.perf_counter() - t0
    return {
        "output": str(output_mp4),
        "mode": "rhythmgame",
        "detected_style": scene.get("detectedStyleId"),
        "active_style": scene.get("activeStyleId"),
        "bytes": output_mp4.stat().st_size if output_mp4.is_file() else 0,
        "width": width,
        "height": height,
        "fps": fps,
        "frames": total_frames,
        "shards": num_workers,
        "encoder": "gpu_numba_nvenc",
        "start": clip_start,
        "duration": clip_dur,
        "drop_time": scene.get("dropTime"),
        "key": scene.get("key"),
        "active_lanes": lanes,
        "harmony_label": scene.get("harmonyLabel"),
        "detected_instruments": scene.get("detectedInstruments"),
        "combined": False,
        "keyframes_only": False,
        "atmosphere": atmo,
        "banners": [],
        "keyframes": {},
        "arrangement_cues": [{"time": round(float(c["time"]), 2), "label": c["label"]} for c in (scene.get("cues") or [])],
        "loop": None,
        "elapsed_seconds": round(elapsed, 2),
    }
