#!/usr/bin/env python3
"""Export sample-accurate, independently playable MP3 buffers for MusicScope.

Each 4-second playable interval is encoded with a 100 ms context guard on both
sides (clamped at the source boundaries). The manifest tells synchronized
players which part of each decoded MP3 buffer belongs on the original timeline.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Iterable

SAMPLE_RATE = 44_100
CHANNELS = 2
SEGMENT_SECONDS = 4
SEGMENT_SAMPLES = SAMPLE_RATE * SEGMENT_SECONDS
GUARD_SAMPLES = SAMPLE_RATE // 10
MPEG_AUDIO_FRAME_SAMPLES = 1_152
TRACK_BITRATES = {
    "original": 320_000,
    "vocals": 192_000,
    "drums": 192_000,
    "bass": 192_000,
    "other": 192_000,
}
TRACK_NAMES = tuple(TRACK_BITRATES)
CONTRACT_VERSION = 1


def segment_bounds(
    total_frames: int,
    segment_samples: int = SEGMENT_SAMPLES,
    guard_samples: int = GUARD_SAMPLES,
    mpeg_frame_samples: int = MPEG_AUDIO_FRAME_SAMPLES,
) -> list[dict[str, int]]:
    """Return exact playable and encoded sample boundaries for the whole file."""
    if total_frames <= 0:
        raise ValueError("audio must contain at least one sample frame")
    if segment_samples <= 0 or guard_samples < 0 or mpeg_frame_samples <= 0:
        raise ValueError("segment and MPEG frame sizes must be positive")

    result: list[dict[str, int]] = []
    count = (total_frames + segment_samples - 1) // segment_samples
    for index in range(count):
        playable_start = index * segment_samples
        playable_end = min(playable_start + segment_samples, total_frames)
        encoded_start = max(
            0,
            ((playable_start - guard_samples) // mpeg_frame_samples)
            * mpeg_frame_samples,
        )
        guarded_end = playable_end + guard_samples
        encoded_end = min(
            total_frames,
            ((guarded_end + mpeg_frame_samples - 1) // mpeg_frame_samples)
            * mpeg_frame_samples,
        )
        if not (
            0 <= encoded_start <= playable_start < playable_end <= encoded_end <= total_frames
        ):
            raise AssertionError("invalid encoded/playable sample bounds")
        result.append(
            {
                "index": index,
                "playable_start_sample": playable_start,
                "playable_end_sample": playable_end,
                "encoded_start_sample": encoded_start,
                "encoded_end_sample": encoded_end,
            }
        )

    cursor = 0
    for item in result:
        if item["playable_start_sample"] != cursor:
            raise AssertionError("playable intervals are not contiguous")
        cursor = item["playable_end_sample"]
    if cursor != total_frames:
        raise AssertionError("playable intervals do not cover the entire source")
    return result


def require_audio_libraries():
    try:
        import numpy as np
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError(
            "This exporter requires the existing Python environment's numpy and soundfile packages"
        ) from exc
    return np, sf


def resolve_ffmpeg(explicit: str | None = None) -> str:
    if explicit:
        candidate = shutil.which(explicit) or explicit
        if not Path(candidate).is_file():
            raise FileNotFoundError("ffmpeg executable not found: " + explicit)
        return str(Path(candidate).resolve())

    candidate = shutil.which("ffmpeg")
    if candidate:
        return str(Path(candidate).resolve())

    if importlib.util.find_spec("imageio_ffmpeg") is not None:
        import imageio_ffmpeg

        candidate = imageio_ffmpeg.get_ffmpeg_exe()
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())

    raise FileNotFoundError(
        "ffmpeg was not found on PATH or through the installed imageio_ffmpeg package"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _decode_frame_count(path: Path, sf: Any) -> tuple[int, int, int]:
    """Decode all audio and count emitted frames; metadata estimates do not suffice."""
    decoded_frames = 0
    with sf.SoundFile(str(path), mode="r") as audio:
        sample_rate = int(audio.samplerate)
        channels = int(audio.channels)
        while True:
            block = audio.read(65_536, dtype="float32", always_2d=True)
            if block.shape[0] == 0:
                break
            decoded_frames += int(block.shape[0])
    return decoded_frames, sample_rate, channels


def _encode_one_segment(
    *,
    source: Path,
    destination: Path,
    bounds: dict[str, int],
    bitrate: int,
    ffmpeg: str,
    sf: Any,
) -> dict[str, Any]:
    encoded_start = bounds["encoded_start_sample"]
    encoded_end = bounds["encoded_end_sample"]
    pcm_frames = encoded_end - encoded_start
    if pcm_frames <= 0:
        raise AssertionError("empty encoded buffer")

    with sf.SoundFile(str(source), mode="r") as audio:
        if (
            int(audio.samplerate) != SAMPLE_RATE
            or int(audio.channels) != CHANNELS
            or int(audio.seek(encoded_start)) != encoded_start
        ):
            raise RuntimeError("source changed or seek failed: " + source.name)
        pcm = audio.read(pcm_frames, dtype="float32", always_2d=True)
    if pcm.shape != (pcm_frames, CHANNELS):
        raise RuntimeError(
            f"short PCM read for {source.name}: expected {pcm_frames}, got {pcm.shape[0]}"
        )

    fd, temporary_name = tempfile.mkstemp(
        prefix="." + destination.stem + ".",
        suffix=".tmp.mp3",
        dir=str(destination.parent),
    )
    os.close(fd)
    temporary = Path(temporary_name)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-threads",
        "1",
        "-f",
        "f32le",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        str(CHANNELS),
        "-i",
        "pipe:0",
        "-map_metadata",
        "-1",
        "-vn",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        str(CHANNELS),
        "-c:a",
        "libmp3lame",
        "-threads",
        "1",
        "-b:a",
        f"{bitrate // 1000}k",
        "-write_xing",
        "1",
        "-id3v2_version",
        "0",
        "-f",
        "mp3",
        str(temporary),
    ]
    try:
        result = subprocess.run(
            command,
            input=pcm.tobytes(order="C"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        del pcm
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed for {source.name}: {detail}")
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("ffmpeg produced an empty MP3: " + source.name)

        decoded_frames, sample_rate, channels = _decode_frame_count(temporary, sf)
        expected_frames = pcm_frames
        if (
            decoded_frames != expected_frames
            or sample_rate != SAMPLE_RATE
            or channels != CHANNELS
        ):
            raise RuntimeError(
                f"decoded MP3 mismatch for {source.name} segment {bounds['index']}: "
                f"expected {expected_frames} frames, {SAMPLE_RATE} Hz, {CHANNELS} channels; "
                f"got {decoded_frames} frames, {sample_rate} Hz, {channels} channels"
            )

        os.replace(temporary, destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass

    playable_start = bounds["playable_start_sample"]
    playable_end = bounds["playable_end_sample"]
    buffer_frames = encoded_end - encoded_start
    record = {
        "index": bounds["index"],
        "start": playable_start / SAMPLE_RATE,
        "duration": (playable_end - playable_start) / SAMPLE_RATE,
        "offset": (playable_start - encoded_start) / SAMPLE_RATE,
        "buffer_duration": buffer_frames / SAMPLE_RATE,
        "bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
    }
    for key in ("start", "duration", "offset", "buffer_duration"):
        if not math.isfinite(record[key]):
            raise AssertionError("non-finite value in segment record")
    if record["offset"] + record["duration"] > record["buffer_duration"] + 1e-12:
        raise AssertionError("playable interval extends beyond decoded buffer")
    return record


def _inspect_sources(input_dir: Path, sf: Any) -> tuple[dict[str, Path], dict[str, dict[str, Any]], int]:
    paths: dict[str, Path] = {}
    metadata: dict[str, dict[str, Any]] = {}
    common: tuple[int, int, int] | None = None
    for name in TRACK_NAMES:
        source = input_dir / (name + ".wav")
        if not source.is_file():
            raise FileNotFoundError("missing input WAV: " + str(source))
        info = sf.info(str(source))
        if str(info.format).upper() != "WAV":
            raise ValueError(f"{source.name} is not a WAV file")
        shape = (int(info.frames), int(info.samplerate), int(info.channels))
        if shape[1:] != (SAMPLE_RATE, CHANNELS):
            raise ValueError(
                f"{source.name} must be stereo {SAMPLE_RATE} Hz; "
                f"got {shape[2]} channels at {shape[1]} Hz"
            )
        if common is None:
            common = shape
        elif shape != common:
            raise ValueError(
                f"all input WAVs must have identical frame count, sample rate, and channels; "
                f"{source.name} has {shape}, expected {common}"
            )
        stat = source.stat()
        paths[name] = source
        metadata[name] = {
            "file": source.name,
            "bytes": int(stat.st_size),
            "frames": shape[0],
            "sample_rate": shape[1],
            "channels": shape[2],
            "format": str(info.format),
            "subtype": str(info.subtype),
        }
    assert common is not None
    return paths, metadata, common[0]


def _generation_hash(
    source_metadata: dict[str, dict[str, Any]],
    encoded_tracks: dict[str, list[dict[str, Any]]],
) -> str:
    payload = {
        "version": CONTRACT_VERSION,
        "segment_seconds": SEGMENT_SECONDS,
        "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS,
        "guard_samples": GUARD_SAMPLES,
        "mpeg_audio_frame_samples": MPEG_AUDIO_FRAME_SAMPLES,
        "tracks": {
            name: {
                "source": source_metadata[name],
                "bitrate": TRACK_BITRATES[name],
                "segments": encoded_tracks[name],
            }
            for name in TRACK_NAMES
        },
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    fd, temporary_name = tempfile.mkstemp(
        prefix="." + path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _build_archive(stage: Path, archive: Path, job_id: str) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix="." + archive.name + ".",
        suffix=".tmp",
        dir=str(archive.parent),
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with tarfile.open(temporary, mode="w:gz", compresslevel=6) as bundle:
            bundle.add(stage / "playback.json", arcname=f"{job_id}/playback.json")
            for directory, subdirs, files in os.walk(stage / "segments"):
                subdirs.sort()
                files.sort()
                directory_path = Path(directory)
                for filename in files:
                    path = directory_path / filename
                    arcname = f"{job_id}/{path.relative_to(stage).as_posix()}"
                    bundle.add(path, arcname=arcname)
        os.replace(temporary, archive)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def export(
    *,
    input_dir: Path,
    output_dir: Path,
    job_id: str | None = None,
    archive: Path | None = None,
    ffmpeg: str | None = None,
    workers: int = 2,
) -> dict[str, Any]:
    if workers not in (1, 2):
        raise ValueError("workers must be 1 or 2")
    np, sf = require_audio_libraries()
    input_dir = input_dir.expanduser().resolve(strict=True)
    if not input_dir.is_dir():
        raise NotADirectoryError(str(input_dir))
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError("output directory already exists: " + str(output_dir))
    chosen_job_id = job_id or input_dir.name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", chosen_job_id):
        raise ValueError("job ID must use only letters, digits, dot, underscore, or dash")
    ffmpeg_executable = resolve_ffmpeg(ffmpeg)
    sources, source_metadata, total_frames = _inspect_sources(input_dir, sf)
    bounds = segment_bounds(total_frames)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if archive is not None:
        archive = archive.expanduser().resolve()
        if archive.exists():
            raise FileExistsError("archive already exists: " + str(archive))
        if archive == output_dir or output_dir in archive.parents:
            raise ValueError("archive path must be outside the output directory")

    stage = Path(
        tempfile.mkdtemp(prefix="." + output_dir.name + ".staging-", dir=str(output_dir.parent))
    )
    try:
        for name in TRACK_NAMES:
            (stage / "segments" / name).mkdir(parents=True, exist_ok=True)

        tasks: list[tuple[str, Path, dict[str, int], int, Path]] = []
        for name in TRACK_NAMES:
            for boundary in bounds:
                destination = stage / "segments" / name / f"{boundary['index']:04d}.mp3"
                tasks.append(
                    (name, sources[name], boundary, TRACK_BITRATES[name], destination)
                )

        encoded_tracks: dict[str, list[dict[str, Any]]] = {
            name: [] for name in TRACK_NAMES
        }

        def run_task(task: tuple[str, Path, dict[str, int], int, Path]):
            name, source, boundary, bitrate, destination = task
            record = _encode_one_segment(
                source=source,
                destination=destination,
                bounds=boundary,
                bitrate=bitrate,
                ffmpeg=ffmpeg_executable,
                sf=sf,
            )
            return name, record

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_task, task) for task in tasks]
            for future in concurrent.futures.as_completed(futures):
                name, record = future.result()
                encoded_tracks[name].append(record)

        for records in encoded_tracks.values():
            records.sort(key=lambda item: item["index"])

        generation = _generation_hash(source_metadata, encoded_tracks)
        duration = total_frames / SAMPLE_RATE
        manifest = {
            "version": CONTRACT_VERSION,
            "generation": generation,
            "segment_seconds": SEGMENT_SECONDS,
            "sample_rate": SAMPLE_RATE,
            "duration": duration,
            "tracks": {
                name: {"segments": encoded_tracks[name]} for name in TRACK_NAMES
            },
        }
        report = {
            "job_id": chosen_job_id,
            "generation": generation,
            "duration": duration,
            "sample_rate": SAMPLE_RATE,
            "tracks": {
                name: {
                    "duration": sum(item["duration"] for item in encoded_tracks[name]),
                    "segment_count": len(encoded_tracks[name]),
                    "bytes": sum(item["bytes"] for item in encoded_tracks[name]),
                }
                for name in TRACK_NAMES
            },
        }
        _write_json_atomic(stage / "export-report.json", report)
        _write_json_atomic(stage / "playback.json", manifest)

        if archive is not None:
            _build_archive(stage, archive, chosen_job_id)
        os.replace(stage, output_dir)
        return {
            "job_id": chosen_job_id,
            "output_dir": str(output_dir),
            "manifest": str(output_dir / "playback.json"),
            "generation": generation,
            "duration": duration,
            "tracks": report["tracks"],
            "archive": str(archive) if archive is not None else None,
        }
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def _run_boundary_self_test() -> int:
    expected_frames = 8_561_664
    bounds = segment_bounds(expected_frames)
    if len(bounds) != 49:
        raise AssertionError(f"expected 49 segments, got {len(bounds)}")
    if bounds[0]["playable_start_sample"] != 0:
        raise AssertionError("first playable segment must start at sample zero")
    if bounds[0]["encoded_start_sample"] != 0:
        raise AssertionError("first MP3 buffer must clamp to sample zero")
    if bounds[0]["encoded_end_sample"] != 180_864:
        raise AssertionError("first MP3 buffer must include the rounded right guard")
    if bounds[1]["encoded_start_sample"] != 171_648:
        raise AssertionError("second MP3 buffer must include the rounded left guard")
    if bounds[-1]["encoded_start_sample"] != 8_462_592:
        raise AssertionError("last MP3 buffer must include the rounded left guard")
    if bounds[-1]["playable_end_sample"] != expected_frames:
        raise AssertionError("last playable segment must end at the exact source length")
    if bounds[-1]["playable_end_sample"] - bounds[-1]["playable_start_sample"] != 94_464:
        raise AssertionError("unexpected final playable segment length")
    for item in bounds:
        playable_start = item["playable_start_sample"]
        playable_end = item["playable_end_sample"]
        expected_start = max(
            0,
            ((playable_start - GUARD_SAMPLES) // MPEG_AUDIO_FRAME_SAMPLES)
            * MPEG_AUDIO_FRAME_SAMPLES,
        )
        guarded_end = playable_end + GUARD_SAMPLES
        expected_end = min(
            expected_frames,
            ((guarded_end + MPEG_AUDIO_FRAME_SAMPLES - 1) // MPEG_AUDIO_FRAME_SAMPLES)
            * MPEG_AUDIO_FRAME_SAMPLES,
        )
        if (
            item["encoded_start_sample"] != expected_start
            or item["encoded_end_sample"] != expected_end
        ):
            raise AssertionError("MPEG-frame guard rounding is incorrect")
    for left, right in zip(bounds, bounds[1:]):
        if left["playable_end_sample"] != right["playable_start_sample"]:
            raise AssertionError("playable segments have a gap or overlap")
    return len(bounds)


def _best_correlation_lag(expected: Any, actual: Any, radius: int = 16) -> tuple[int, float]:
    import numpy as np

    reference = np.asarray(expected, dtype=np.float64).reshape(-1)
    decoded = np.asarray(actual, dtype=np.float64).reshape(-1)
    best_lag = 0
    best_score = -math.inf
    for lag in range(-radius, radius + 1):
        if lag < 0:
            left = reference[-lag:]
            right = decoded[: len(decoded) + lag]
        elif lag > 0:
            left = reference[:-lag]
            right = decoded[lag:]
        else:
            left = reference
            right = decoded
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator == 0.0:
            continue
        score = float(np.dot(left, right) / denominator)
        if score > best_score:
            best_lag, best_score = lag, score
    return best_lag, best_score


def _run_codec_self_test(ffmpeg: str) -> dict[str, Any]:
    np, sf = require_audio_libraries()
    frames = 12 * SAMPLE_RATE
    samples = np.zeros((frames, CHANNELS), dtype=np.float32)
    time = np.arange(frames, dtype=np.float32) / SAMPLE_RATE
    samples[:, 0] = 0.025 * np.sin(2.0 * np.pi * 440.0 * time)
    samples[:, 1] = 0.025 * np.sin(2.0 * np.pi * 660.0 * time)

    marker_length = 2_048
    marker_starts = [
        int(0.25 * SAMPLE_RATE),
        4 * SAMPLE_RATE - marker_length,
        4 * SAMPLE_RATE,
        4 * SAMPLE_RATE + marker_length,
        8 * SAMPLE_RATE - marker_length,
        8 * SAMPLE_RATE,
        8 * SAMPLE_RATE + marker_length,
        int(11.5 * SAMPLE_RATE),
    ]
    for marker_index, start in enumerate(marker_starts):
        rng = np.random.default_rng(700 + marker_index)
        marker = rng.normal(0.0, 0.10, size=marker_length).astype(np.float32)
        marker[marker_length // 2] += 0.8
        samples[start : start + marker_length, 0] += marker
        samples[start : start + marker_length, 1] -= marker * 0.65
    impulse_samples = [
        0,
        SAMPLE_RATE // 10,
        4 * SAMPLE_RATE - 1,
        4 * SAMPLE_RATE,
        4 * SAMPLE_RATE + 1,
        8 * SAMPLE_RATE - 1,
        8 * SAMPLE_RATE,
        8 * SAMPLE_RATE + 1,
        frames - 1,
    ]
    for index, sample in enumerate(impulse_samples):
        amplitude = 0.9 if index % 2 == 0 else -0.7
        samples[sample, 0] = amplitude
        samples[sample, 1] = -amplitude * 0.75

    with tempfile.TemporaryDirectory(prefix="musicscope-segment-selftest-") as temp_dir:
        root = Path(temp_dir)
        source = root / "impulses.wav"
        segment_dir = root / "segments"
        segment_dir.mkdir()
        sf.write(str(source), samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        source_samples, source_rate = sf.read(
            str(source), dtype="float32", always_2d=True
        )
        if source_rate != SAMPLE_RATE or source_samples.shape != (frames, CHANNELS):
            raise AssertionError("self-test WAV has unexpected shape")
        bounds = segment_bounds(frames)
        records = []
        for boundary in bounds:
            destination = segment_dir / f"{boundary['index']:04d}.mp3"
            record = _encode_one_segment(
                source=source,
                destination=destination,
                bounds=boundary,
                bitrate=TRACK_BITRATES["original"],
                ffmpeg=ffmpeg,
                sf=sf,
            )
            decoded, decoded_rate = sf.read(
                str(destination), dtype="float32", always_2d=True
            )
            expected_frames = (
                boundary["encoded_end_sample"] - boundary["encoded_start_sample"]
            )
            if decoded_rate != SAMPLE_RATE or decoded.shape != (expected_frames, CHANNELS):
                raise AssertionError("self-test MP3 decode dimensions are incorrect")
            records.append(record)

            for marker_start in marker_starts:
                marker_end = marker_start + marker_length
                if (
                    boundary["encoded_start_sample"] <= marker_start
                    and marker_end <= boundary["encoded_end_sample"]
                ):
                    source_start = marker_start
                    expected = source_samples[
                        source_start : source_start + marker_length, 0
                    ]
                    actual_start = source_start - boundary["encoded_start_sample"]
                    actual = decoded[
                        actual_start : actual_start + marker_length, 0
                    ]
                    lag, score = _best_correlation_lag(expected, actual)
                    if lag != 0 or score < 0.25:
                        raise AssertionError(
                            f"segment {boundary['index']} marker misaligned: "
                            f"best lag {lag} samples, correlation {score:.3f}"
                        )

        if sum(item["bytes"] for item in records) <= 0:
            raise AssertionError("self-test created no MP3 data")
        return {
            "status": "passed",
            "segments": len(records),
            "decoded_sample_alignment": "cross-correlation peak at zero lag",
            "boundary_impulses": len(impulse_samples),
        }


def run_self_tests() -> dict[str, Any]:
    boundary_count = _run_boundary_self_test()
    result: dict[str, Any] = {
        "boundary_samples": "passed",
        "music_scope_segment_count": boundary_count,
    }
    try:
        np, sf = require_audio_libraries()
    except RuntimeError as exc:
        result["encode_decode"] = {"status": "skipped", "reason": str(exc)}
        return result

    try:
        ffmpeg = resolve_ffmpeg()
    except FileNotFoundError as exc:
        result["encode_decode"] = {"status": "skipped", "reason": str(exc)}
        return result
    result["encode_decode"] = _run_codec_self_test(ffmpeg)
    return result


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create synchronized, sample-accurate 4-second MP3 segments."
    )
    parser.add_argument("--input-dir", type=Path, help="directory containing the five stem WAVs")
    parser.add_argument("--output-dir", type=Path, help="new job directory to create")
    parser.add_argument("--job-id", help="job ID; defaults to the input directory name")
    parser.add_argument(
        "--archive",
        type=Path,
        help="optional .tar.gz output whose top-level directory is the job ID",
    )
    parser.add_argument("--ffmpeg", help="explicit ffmpeg executable path")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="check boundary math and, when available, MP3 encode/decode alignment",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_tests(), ensure_ascii=False, allow_nan=False, indent=2))
        return 0
    if args.input_dir is None or args.output_dir is None:
        parser.error("--input-dir and --output-dir are required unless --self-test is used")

    report = export(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        job_id=args.job_id,
        archive=args.archive,
        ffmpeg=args.ffmpeg,
        workers=args.workers,
    )
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, FileExistsError, NotADirectoryError, ValueError, RuntimeError) as exc:
        print(f"export_segmented: {exc}", file=sys.stderr)
        raise SystemExit(2)

