"""CPU drum-hit transcription using the public 3-class ONNX checkpoint.

The upstream checkpoint is a frame-level multi-label classifier.  Each frame
has independent kick, snare, and hi-hat logits, so simultaneous hits are kept.
Its sigmoid outputs are model scores, not calibrated probabilities.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import tempfile
from typing import Any
from urllib.request import Request, urlopen

import librosa
import numpy as np
from scipy.special import expit


MODEL_REPOSITORY = "FrancescoZumo/frame_level_drum_classifier"
MODEL_REVISION = "71271b7c304956f43545b96ec358c57e559f2f01"
MODEL_URL = (
    "https://raw.githubusercontent.com/"
    f"{MODEL_REPOSITORY}/{MODEL_REVISION}/drum_cnn.onnx"
)
MODEL_SHA256 = "cb9957b2dab5df6b91064674a319a5d44f191f32b5e7c48e24960a107f07cae7"
MODEL_SIZE_BYTES = 1_170_784
MODEL_FILENAME = f"drum_cnn-{MODEL_REVISION[:8]}.onnx"
# The same bytes were initially cached while the URL pointed at current main.
_PREVIOUS_CACHE_FILENAME = "drum_cnn-32b1c9e4.onnx"

SAMPLE_RATE = 22_050
HOP_LENGTH = 256
N_FFT = 1_024
N_MELS = 80
CONTEXT = 3
WINDOW_SIZE = 2 * CONTEXT + 1
BATCH_SIZE = 4_096
THRESHOLD = 0.5
FRAME_SECONDS = HOP_LENGTH / SAMPLE_RATE
MAX_MODEL_BYTES = 2 * 1024 * 1024

_CLASSES = ("kick", "snare", "hihat")
_EVENT_TYPES = {"kick": "kick", "snare": "snare", "hihat": "hi_hat"}
_METHOD = (
    "frame_level_drum_classifier@71271b7 "
    "(independent sigmoid rising edge >0.5; raw uncalibrated score)"
)
_VERIFIED_MODEL_STATS: dict[str, tuple[int, int]] = {}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _verify_model_bytes(data: bytes) -> None:
    if len(data) != MODEL_SIZE_BYTES:
        raise RuntimeError(
            f"Drum model size mismatch: expected {MODEL_SIZE_BYTES} bytes, "
            f"received {len(data)}."
        )
    digest = _sha256(data)
    if digest != MODEL_SHA256:
        raise RuntimeError(
            f"Drum model SHA-256 mismatch: expected {MODEL_SHA256}, "
            f"received {digest}."
        )


def _verify_model_file(path: Path) -> None:
    stat = path.stat()
    if stat.st_size != MODEL_SIZE_BYTES:
        raise RuntimeError(
            f"Drum model size mismatch: expected {MODEL_SIZE_BYTES} bytes, "
            f"received {stat.st_size}."
        )

    cache_key = str(path.resolve())
    signature = (stat.st_size, stat.st_mtime_ns)
    if _VERIFIED_MODEL_STATS.get(cache_key) == signature:
        return

    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for block in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != MODEL_SHA256:
        _VERIFIED_MODEL_STATS.pop(cache_key, None)
        raise RuntimeError(
            f"Drum model SHA-256 mismatch: expected {MODEL_SHA256}, "
            f"received {actual}."
        )
    _VERIFIED_MODEL_STATS[cache_key] = signature


def _ensure_model_path(model_dir: Path) -> Path:
    """Return the pinned model file, downloading it atomically if absent."""
    target = Path(model_dir) / MODEL_FILENAME
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        for cached_path in (
            target,
            target.parent / _PREVIOUS_CACHE_FILENAME,
        ):
            if cached_path.exists():
                _verify_model_file(cached_path)
                return cached_path

        request = Request(
            MODEL_URL,
            headers={"User-Agent": "MusicScope local model loader"},
        )
        with urlopen(request, timeout=30) as response:
            data = response.read(MAX_MODEL_BYTES + 1)
        if len(data) > MAX_MODEL_BYTES:
            raise RuntimeError(
                f"Drum model download exceeded {MAX_MODEL_BYTES} bytes."
            )
        _verify_model_bytes(data)

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".drum-cnn-",
                suffix=".tmp",
                dir=target.parent,
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(data)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, target)
            stat = target.stat()
            _VERIFIED_MODEL_STATS[str(target.resolve())] = (
                stat.st_size,
                stat.st_mtime_ns,
            )
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
        return target
    except Exception as exc:
        if isinstance(exc, RuntimeError) and str(exc).startswith("Drum model"):
            raise
        raise RuntimeError(
            "Could not obtain the pinned drum transcription model. "
            f"Expected {MODEL_URL} with SHA-256 {MODEL_SHA256}."
        ) from exc


@lru_cache(maxsize=2)
def _get_session(model_path: str) -> Any:
    """Create a reusable ONNX Runtime CPU session with two worker threads."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "Drum transcription requires the CPU package 'onnxruntime'. "
            "Install it in the MusicScope environment and retry."
        ) from exc

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 2
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        return ort.InferenceSession(
            model_path,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise RuntimeError(f"Could not load drum ONNX model at {model_path}.") from exc


def _validate_and_resample(audio: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    sample_rate = int(sr)
    if sample_rate <= 0:
        raise ValueError("sr must be a positive sample rate.")
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim != 1:
        raise ValueError("transcribe_drums expects a mono, one-dimensional array.")
    if not np.isfinite(y).all():
        raise ValueError("audio contains NaN or infinite samples.")
    source_duration = y.size / sample_rate
    if y.size and sample_rate != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    return np.asarray(y, dtype=np.float32), source_duration


def _extract_features(y: np.ndarray) -> np.ndarray:
    """Match the author's librosa preprocessing and return (3, 96, frames)."""
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # librosa's default Savitzky-Golay width is 9. Pad only very short clips
    # to make that derivative well-defined, then keep their original frames.
    frame_count = log_mel.shape[-1]
    if frame_count < 9:
        pad = 9 - frame_count
        left = pad // 2
        right = pad - left
        padded = np.pad(log_mel, ((0, 0), (left, right)), mode="edge")
        delta = librosa.feature.delta(padded)[..., left : left + frame_count]
        delta2 = librosa.feature.delta(padded, order=2)[..., left : left + frame_count]
    else:
        delta = librosa.feature.delta(log_mel)
        delta2 = librosa.feature.delta(log_mel, order=2)

    return np.asarray(np.stack((log_mel, delta, delta2), axis=0), dtype=np.float32)


def _predict_logits(features: np.ndarray, model_path: Path) -> np.ndarray:
    windows = _make_windows(features)

    session = _get_session(str(model_path.resolve()))
    chunks: list[np.ndarray] = []
    for start in range(0, len(windows), BATCH_SIZE):
        batch = np.ascontiguousarray(
            windows[start : start + BATCH_SIZE], dtype=np.float32
        )
        try:
            logits = session.run(None, {"input": batch})[0]
        except Exception as exc:
            raise RuntimeError("Drum ONNX inference failed.") from exc
        logits = np.asarray(logits, dtype=np.float32)
        expected_shape = (len(batch), len(_CLASSES))
        if logits.shape != expected_shape:
            raise RuntimeError(
                f"Drum ONNX output shape mismatch: expected {expected_shape}, "
                f"received {logits.shape}."
            )
        if not np.isfinite(logits).all():
            raise RuntimeError("Drum ONNX inference returned non-finite logits.")
        chunks.append(logits)
    if not chunks:
        return np.empty((0, len(_CLASSES)), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def _make_windows(features: np.ndarray) -> np.ndarray:
    padded = np.pad(
        features,
        ((0, 0), (0, 0), (CONTEXT, CONTEXT)),
        mode="constant",
    )
    # View shape before transpose: (channels, mels, frames, window).
    return np.lib.stride_tricks.sliding_window_view(
        padded,
        window_shape=WINDOW_SIZE,
        axis=2,
    ).transpose(2, 0, 3, 1)


def _events_from_probabilities(
    probabilities: np.ndarray,
    duration_seconds: float,
) -> list[dict[str, object]]:
    """Turn thresholded frame activations into independent drum-hit events."""
    if probabilities.ndim != 2 or probabilities.shape[1] != len(_CLASSES):
        raise ValueError("probabilities must have shape (frames, 3).")
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Drum model returned non-finite sigmoid scores.")

    events: list[dict[str, object]] = []
    for class_index, model_class in enumerate(_CLASSES):
        active = probabilities[:, class_index] > THRESHOLD
        starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
        ends = np.flatnonzero(active & ~np.r_[active[1:], False])
        for start, end in zip(starts, ends, strict=True):
            raw_timestamp = float(start * FRAME_SECONDS)
            if raw_timestamp >= duration_seconds:
                continue
            timestamp = round(raw_timestamp, 4)
            if timestamp >= duration_seconds:
                timestamp = math.floor(raw_timestamp * 10_000) / 10_000

            predicted_duration = float((end - start + 1) * FRAME_SECONDS)
            remaining_ticks = max(
                0,
                math.floor((duration_seconds - timestamp) * 10_000),
            )
            duration_ticks = min(round(predicted_duration * 10_000), remaining_ticks)
            if duration_ticks <= 0:
                continue
            events.append(
                {
                    "timestamp": timestamp,
                    "duration": duration_ticks / 10_000,
                    "instrument": "drums",
                    "event_type": _EVENT_TYPES[model_class],
                    # This is the model's raw sigmoid at onset, without
                    # calibration; keep the numeric score and label it in method.
                    "confidence": float(probabilities[start, class_index]),
                    "confidence_kind": "model",
                    "source": "model",
                    "verified": False,
                    "method": _METHOD,
                }
            )

    class_order = {event_type: index for index, event_type in enumerate(_EVENT_TYPES.values())}
    events.sort(key=lambda event: (event["timestamp"], class_order[event["event_type"]]))
    return events


def transcribe_drums(
    audio: np.ndarray,
    sr: int,
    model_dir: Path,
) -> list[dict[str, object]]:
    """Transcribe kick/snare/hi-hat hits from mono audio using the CPU ONNX model.

    `confidence` preserves the ONNX model's uncalibrated sigmoid score at the
    onset frame. The independent class heads allow simultaneous hits.
    """
    y, duration_seconds = _validate_and_resample(audio, sr)
    if y.size == 0 or not np.any(y):
        return []

    model_path = _ensure_model_path(Path(model_dir))
    features = _extract_features(y)
    logits = _predict_logits(features, model_path)
    probabilities = np.asarray(expit(logits), dtype=np.float32)
    return _events_from_probabilities(probabilities, duration_seconds)
