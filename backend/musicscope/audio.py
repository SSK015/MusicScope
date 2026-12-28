from pathlib import Path
import subprocess
import numpy as np
import soundfile as sf
from .config import MAX_SECONDS, THREADS


def decode(source: Path, destination: Path):
    import imageio_ffmpeg
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
               '-nostdin', '-y', '-threads', str(THREADS), '-i', str(source),
               '-map', '0:a:0', '-vn', '-t', str(MAX_SECONDS + 1), '-ac', '2', '-ar', '44100',
               '-c:a', 'pcm_f32le', str(destination)]
    run = subprocess.run(command, capture_output=True, timeout=180,
                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if run.returncode:
        raise ValueError('Could not decode audio: ' + run.stderr.decode('utf-8', errors='replace')[-600:])
    info = sf.info(destination)
    if info.duration > MAX_SECONDS:
        raise ValueError(f'The MVP supports clips up to {MAX_SECONDS // 60} minutes. Trim the desired segment before analysis. Truncated audio is not analyzed.')
    if info.duration < 1:
        raise ValueError('Audio must be at least 1 second long.')
    y, sr = sf.read(destination, dtype='float32', always_2d=True)
    if not np.isfinite(y).all():
        raise ValueError('The audio contains invalid values.')
    return y, sr


def peaks(y, count=3000):
    """Even bins span the entire original duration, including the trailing sample."""
    y = np.max(np.abs(y), axis=1) if y.ndim == 2 else np.abs(y)
    if not len(y):
        return []
    edges = np.linspace(0, len(y), min(count, len(y)) + 1, dtype=int)
    values = np.maximum.reduceat(y, edges[:-1])
    scale = max(float(values.max()), 1e-8)
    return np.round(values / scale, 5).tolist()
