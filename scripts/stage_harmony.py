"""Stem-based key and chord analysis for the offline Stage exporter."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np

_CACHE_VERSION = 6
_SR = 11025
_HOP = 1024
_LETTERS = "CDEFGAB"
_NATURAL = (0, 2, 4, 5, 7, 9, 11)
_SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
}
_QUALITIES = {
    "major": ("major", "minor", "minor", "major", "major", "minor", "diminished"),
    "minor": ("minor", "diminished", "major", "minor", "minor", "major", "major"),
}
_ROMANS = ("I", "II", "III", "IV", "V", "VI", "VII")
_KEY_NAMES = {
    "major": ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"),
    "minor": ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"),
}
_KS = {
    "major": (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
    "minor": (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
}
_TEMPERLEY = {
    "major": (5, 2, 3.5, 2, 4.5, 4, 2, 4.5, 2, 3.5, 1.5, 4),
    "minor": (5, 2, 3.5, 4.5, 2, 4, 2, 4.5, 3.5, 2, 1.5, 4),
}


def _pitch_class(name: str) -> int:
    return (_NATURAL[_LETTERS.index(name[0].upper())] + name[1:].count("#") - name[1:].count("b")) % 12


def _parse_key(value: str) -> tuple[int, str, str]:
    match = re.fullmatch(r"\s*([A-Ga-g])([#b]?)\s*((?i:major|minor|maj|min)|[mM])?\s*", value)
    if not match:
        raise ValueError("Key must be a note with optional major or minor mode, such as Bb or F# minor.")
    note = match[1].upper() + match[2]
    suffix = match[3] or "major"
    mode = "minor" if suffix == "m" or suffix.lower() in ("minor", "min") else "major"
    return _pitch_class(note), mode, note


def _estimate_key(chroma: np.ndarray) -> tuple[int, str, str]:
    def centered(values: np.ndarray) -> np.ndarray:
        values = values - values.mean()
        return values / max(float(np.linalg.norm(values)), 1e-9)

    histogram = centered(chroma.astype(float))
    candidates = []
    for mode in ("major", "minor"):
        profile = 0.5 * centered(np.array(_KS[mode])) + 0.5 * centered(np.array(_TEMPERLEY[mode]))
        for tonic in range(12):
            candidates.append((float(histogram @ np.roll(profile, tonic)), tonic, mode))
    _, tonic, mode = max(candidates, key=lambda candidate: candidate[0])
    return tonic, mode, _KEY_NAMES[mode][tonic]


def _root_degree(root: int, tonic: int, mode: str) -> tuple[int, int]:
    interval = (root - tonic) % 12
    # Prefer raised fourths and lowered sixths and sevenths in a major key.
    chromatic_degrees = (0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6)
    degree = chromatic_degrees[interval]
    delta = interval - _SCALES[mode][degree]
    return degree, delta


def _is_native_chord(root: int, quality: str, tonic: int, mode: str) -> bool:
    degree, alteration = _root_degree(root, tonic, mode)
    if alteration == 0 and quality == _QUALITIES[mode][degree]:
        return True
    interval = (root - tonic) % 12
    # The dominant and leading-tone diminished chord are native to harmonic minor.
    return mode == "minor" and ((interval == 7 and quality == "major")
                                or (interval == 11 and quality == "diminished"))


def _spell_root(root: int, tonic_name: str, degree: int) -> str:
    letter_index = (_LETTERS.index(tonic_name[0]) + degree) % 7
    accidental = (root - _NATURAL[letter_index] + 6) % 12 - 6
    return _LETTERS[letter_index] + ("#" * accidental if accidental > 0 else "b" * -accidental)


def _describe_chord(root: int, quality: str, tonic: int, mode: str, tonic_name: str) -> tuple[str, str, bool]:
    degree, alteration = _root_degree(root, tonic, mode)
    expected = _QUALITIES[mode][degree]
    borrowed = not _is_native_chord(root, quality, tonic, mode)
    prefix = "#" * alteration if alteration > 0 else "b" * -alteration
    if mode == "minor" and (root - tonic) % 12 == 11 and quality == "diminished":
        prefix = ""
    roman = _ROMANS[degree]
    if quality == "diminished":
        roman = roman.lower() + "\u00b0"
    elif quality == "minor":
        roman = roman + "m" if expected == "major" else roman.lower()
    symbol = _spell_root(root, tonic_name, degree)
    symbol += {"major": "", "minor": "m", "diminished": "dim"}[quality]
    return symbol, prefix + roman, borrowed


def _times(values: object, duration: float) -> list[float]:
    if not isinstance(values, (list, tuple)):
        return []
    return sorted({float(v) for v in values if isinstance(v, (float, int)) and np.isfinite(v) and 0 <= v < duration})


def _analysis_windows(result: dict, duration: float) -> list[tuple[float, float]]:
    beats = _times(result.get("beats"), duration)
    downs = _times(result.get("downbeats"), duration)
    differences = np.diff(beats)
    regular = differences[(differences >= 0.18) & (differences <= 1.5)]
    bpm = float(result.get("bpm") or 120)
    beat = float(np.median(regular)) if len(regular) else 60.0 / max(30.0, bpm)
    grid = result.get("grid") or {}
    meter = 3 if grid.get("beats_per_bar") == 3 else 4
    bar = beat * meter
    if len(downs) < 2:
        anchor = beats.index(min(beats, key=lambda t: abs(t - downs[0]))) if beats and downs else 0
        downs = beats[anchor::meter] if beats else []
    if not downs:
        downs = [0.0]

    # Fill missing downbeats without shifting all later bars when beat tracking skips a beat.
    anchors = sorted(set([0.0, *downs, duration]))
    boundaries = [anchors[0]]
    for start, end in zip(anchors, anchors[1:]):
        count = max(1, int(round((end - start) / bar))) if end - start > bar * 1.55 else 1
        for index in range(1, count):
            target = start + (end - start) * index / count
            nearest = min(beats, key=lambda t: abs(t - target)) if beats else target
            boundaries.append(nearest if abs(nearest - target) <= beat * 0.25 else target)
        boundaries.append(end)

    windows = []
    for start, end in zip(boundaries, boundaries[1:]):
        if end - start < 0.05:
            continue
        if meter == 4 and end - start >= beat * 2.6:
            target = (start + end) * 0.5
            candidates = [t for t in beats if start + beat * 0.5 < t < end - beat * 0.5]
            middle = min(candidates, key=lambda t: abs(t - target)) if candidates else target
            if abs(middle - target) > beat * 0.35:
                middle = target
            windows.extend(((start, middle), (middle, end)))
        else:
            windows.append((start, end))
    return windows


def _stem_paths(job_dir: Path) -> dict[str, Path]:
    paths = {}
    for stem in ("bass", "other", "guitar", "piano", "vocals"):
        for extension in (".wav", ".flac", ".mp3"):
            path = job_dir / (stem + extension)
            if path.is_file():
                paths[stem] = path
                break
    return paths


def _stem_chroma(
    path: Path | None,
    frame_count: int,
    *,
    stem_name: str = "",
    preloaded_audio: np.ndarray | None = None,
    sample_rate: int = 44100,
) -> tuple[np.ndarray, np.ndarray]:
    name = stem_name or (path.stem if path is not None else "")
    bass = name == "bass"
    if preloaded_audio is not None:
        mono = preloaded_audio.mean(axis=1) if preloaded_audio.ndim == 2 else preloaded_audio
        if sample_rate == _SR:
            audio = mono.astype(np.float32, copy=False)
        else:
            from scipy.signal import resample_poly
            g = math.gcd(int(sample_rate), _SR)
            audio = resample_poly(mono, _SR // g, int(sample_rate) // g).astype(np.float32, copy=False)
    else:
        assert path is not None
        import soundfile as sf
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sr == _SR:
            audio = mono
        else:
            from scipy.signal import resample_poly
            g = math.gcd(int(sr), _SR)
            audio = resample_poly(mono, _SR // g, int(sr) // g).astype(np.float32, copy=False)
    if len(audio) < _HOP:
        return np.zeros((12, frame_count)), np.zeros(frame_count)
    import librosa
    cqt = np.abs(librosa.cqt(
        audio, sr=_SR, hop_length=_HOP, fmin=librosa.note_to_hz("C1" if bass else "C2"),
        n_bins=60 if bass else 72, bins_per_octave=12, tuning=0.0,
    ))
    # Keep sustained partials and reduce leakage into the two adjacent semitones.
    cqt = librosa.decompose.hpss(cqt, kernel_size=5)[0]
    padded = np.pad(cqt, ((1, 1), (0, 0)))
    cqt = np.maximum(0, cqt - 0.5 * (padded[:-2] + padded[2:]))
    octaves = cqt.reshape(-1, 12, cqt.shape[1])
    if bass:
        weights = np.array((1.0, 0.75, 0.38, 0.18, 0.09))[:, None, None]
        folded = (octaves * weights).sum(axis=0)
    elif name == "vocals":
        folded = (octaves ** 0.8).sum(axis=0)
    else:
        # Favor the guitar/piano chord register when the bass drops out.
        # Upper partials of a power chord otherwise overstate its fifth.
        weights = np.array((1.5, 2.0, 1.0, 0.8, 0.6, 0.5))[:, None, None]
        folded = ((octaves ** 0.8) * weights).sum(axis=0)
    energy = folded.sum(axis=0)
    reference = max(float(np.percentile(energy, 90)), float(energy.max()) * 0.1, 1e-6)
    activity = np.clip((energy / reference - 0.02) / 0.20, 0, 1)
    normalized = folded / np.maximum(energy, 1e-9)
    if bass:
        roots = np.zeros_like(normalized)
        roots[np.argmax(normalized, axis=0), np.arange(normalized.shape[1])] = 1
        normalized = 0.8 * normalized + 0.2 * roots
    result = np.zeros((12, frame_count), dtype=np.float32)
    gate = np.zeros(frame_count, dtype=np.float32)
    n = min(frame_count, normalized.shape[1])
    result[:, :n], gate[:n] = normalized[:, :n], activity[:n]
    return result, gate


def _combined_chroma(
    paths: dict[str, Path],
    duration: float,
    *,
    preloaded_stems: dict[str, np.ndarray] | None = None,
    sample_rate: int = 44100,
    parallel: bool = True,
) -> np.ndarray:
    frames = max(1, int(np.ceil(duration * _SR / _HOP)) + 1)
    combined = np.zeros((12, frames), dtype=np.float32)
    source_keys = set(paths.keys()) | (set(preloaded_stems.keys()) if preloaded_stems else set())
    targets = [stem for stem in ("bass", "other", "guitar", "piano", "vocals") if stem in source_keys]
    if not targets:
        return combined
    computed: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _run_one(stem: str) -> tuple[np.ndarray, np.ndarray]:
        arr = preloaded_stems.get(stem) if preloaded_stems else None
        return _stem_chroma(paths.get(stem), frames, stem_name=stem, preloaded_audio=arr, sample_rate=sample_rate)

    if parallel and len(targets) > 1:
        with ThreadPoolExecutor(max_workers=min(3, len(targets))) as pool:
            futs = {stem: pool.submit(_run_one, stem) for stem in targets}
            for stem, fut in futs.items():
                computed[stem] = fut.result()
    else:
        for stem in targets:
            computed[stem] = _run_one(stem)

    if "bass" in computed:
        chroma, gate = computed["bass"]
        combined += 0.45 * chroma * gate
    harmony = np.zeros_like(combined)
    harmony_gate = np.zeros(frames, dtype=np.float32)
    for stem in ("other", "guitar", "piano"):
        if stem in computed:
            chroma, gate = computed[stem]
            harmony += chroma * gate
            harmony_gate += gate
    combined += 0.45 * harmony / np.maximum(harmony_gate, 1)
    if "vocals" in computed:
        chroma, gate = computed["vocals"]
        combined += 0.10 * chroma * gate
    return combined


def _decode(chroma: np.ndarray, windows: list[tuple[float, float]], tonic: int, mode: str,
            tonic_name: str) -> list[dict]:
    states = [(root, quality) for root in range(12) for quality in ("major", "minor")]
    templates = np.zeros((24, 12))
    prior = np.zeros(24)
    for index, (root, quality) in enumerate(states):
        third = 4 if quality == "major" else 3
        templates[index, [root, (root + third) % 12, (root + 7) % 12]] = [1.45, 0.85, 1]
        # Distorted guitar often supplies only a root and fifth. Break close
        # third-quality ties with the key while leaving clear borrowed triads intact.
        degree, alteration = _root_degree(root, tonic, mode)
        if _is_native_chord(root, quality, tonic, mode):
            prior[index] = 0.065
        elif alteration and quality == "major":
            prior[index] = 0.015
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    diminished = np.zeros((12, 12))
    for root in range(12):
        diminished[root, [root, (root + 3) % 12, (root + 6) % 12]] = [1.45, 0.85, 1]
    diminished /= np.linalg.norm(diminished, axis=1, keepdims=True)
    scores = []
    diminished_scores = []
    usable = []
    for start, end in windows:
        trim = min(0.08, (end - start) * 0.08)
        left = max(0, int((start + trim) * _SR / _HOP))
        right = min(chroma.shape[1], max(left + 1, int((end - trim) * _SR / _HOP)))
        vector = chroma[:, left:right].mean(axis=1) if right > left else np.zeros(12)
        usable.append(float(vector.sum()) > 0.04)
        vector = np.maximum(vector, 0) ** 0.8
        vector /= max(float(np.linalg.norm(vector)), 1e-9)
        scores.append(templates @ vector)
        diminished_scores.append(diminished @ vector)
    if not scores:
        return []
    emissions = np.array(scores) + prior * np.array(usable)[:, None]
    # A fixed change cost suppresses isolated note attacks while allowing clear changes.
    change = np.full((24, 24), 0.10)
    np.fill_diagonal(change, 0)
    for i, (root, _) in enumerate(states):
        for j, (other, _) in enumerate(states):
            if i != j and root == other:
                change[i, j] += 0.035
    value = emissions[0].copy()
    back = []
    for emission in emissions[1:]:
        candidates = value[:, None] - change
        previous = np.argmax(candidates, axis=0)
        back.append(previous)
        value = candidates[previous, np.arange(24)] + emission
    indices = [int(np.argmax(value))]
    for previous in reversed(back):
        indices.append(int(previous[indices[-1]]))
    indices.reverse()

    chords = []
    for i, ((start, end), index) in enumerate(zip(windows, indices)):
        if not usable[i]:
            continue
        root, quality = states[index]
        # Refine a clear diminished triad after the major/minor sequence is smoothed.
        dim_root = int(np.argmax(diminished_scores[i]))
        dim_score = float(diminished_scores[i][dim_root])
        is_diatonic_dim = _is_native_chord(dim_root, "diminished", tonic, mode)
        if dim_score > 0.84 and dim_score > emissions[i, index] + (0.025 if is_diatonic_dim else 0.08):
            root, quality = dim_root, "diminished"
        symbol, roman, borrowed = _describe_chord(root, quality, tonic, mode, tonic_name)
        competitors = np.delete(emissions[i], index)
        score = dim_score if quality == "diminished" else float(emissions[i, index])
        margin = score - float(competitors.max())
        confidence = float(np.clip(0.5 * score + 0.5 * np.clip(0.5 + 4 * margin, 0, 1), 0, 1))
        if chords and chords[-1]["symbol"] == symbol and abs(chords[-1]["endTime"] - start) < 0.002:
            previous = chords[-1]
            old_length = start - previous["startTime"]
            previous["confidence"] = round((previous["confidence"] * old_length + confidence * (end - start)) / (end - previous["startTime"]), 3)
            previous["endTime"] = round(end, 3)
        else:
            chords.append({
                "startTime": round(start, 3), "endTime": round(end, 3), "symbol": symbol,
                "roman": roman, "quality": quality, "isBorrowed": borrowed, "confidence": round(confidence, 3),
            })
    return chords


def _calibrate_relative_key(initial: tuple[int, str, str], chords: list[dict],
                            duration: float) -> tuple[int, str, str]:
    """Resolve relative keys using sustained tonic chords and arrivals at the tonic."""
    tonic, mode, name = initial
    relative_mode = "minor" if mode == "major" else "major"
    relative_root = (tonic + (9 if mode == "major" else 3)) % 12
    relative_name = _spell_root(relative_root, name, 5 if mode == "major" else 2)
    relative = (relative_root, relative_mode, relative_name)

    events = []
    for chord in chords:
        match = re.fullmatch(r"([A-G])([#b]?)(?:m|dim)?", chord["symbol"])
        if match:
            events.append((float(chord["startTime"]), float(chord["endTime"]),
                           _pitch_class(match[1] + match[2]), chord["quality"]))
    if not events:
        return initial
    total = sum(max(0.0, end - start) for start, end, _, _ in events)
    if total <= 0:
        return initial

    def arrival_weight(root: int, quality: str, target: int, target_mode: str) -> float:
        interval = (root - target) % 12
        if interval == 7 and quality == "major":
            return 1.0
        if interval == 11 and quality == "diminished":
            return 0.9
        if interval == 7 and quality == "minor" and target_mode == "minor":
            return 0.7
        if interval == 10 and quality == "major":
            return 0.8
        if interval == 5 and quality == target_mode:
            return 0.65
        if interval == (3 if target_mode == "minor" else 9):
            return 0.25
        return 0.0

    def evidence(candidate: tuple[int, str, str]) -> tuple[float, int, float, float]:
        target, target_mode, _ = candidate
        tonic_duration = 0.0
        count = 0
        cadence = 0.0
        edges = 0.0
        for i, (start, end, root, quality) in enumerate(events):
            if root != target or quality != target_mode:
                continue
            tonic_duration += max(0.0, end - start)
            count += 1
            edge_length = max(0.0, min(end, duration * 0.125) - start)
            edge_length += max(0.0, end - max(start, duration * 0.875))
            edges += edge_length
            if i:
                previous = events[i - 1]
                if abs(start - previous[1]) <= 0.15:
                    cadence += arrival_weight(previous[2], previous[3], target, target_mode)
        score = (0.53 * tonic_duration / total + 0.20 * count / len(events)
                 + 0.22 * cadence / max(1, len(events) - 1)
                 + 0.05 * min(1.0, edges / max(duration * 0.25, 1e-6)))
        return tonic_duration, count, cadence, score

    original_duration, original_count, _, original_score = evidence(initial)
    other_duration, other_count, other_cadence, other_score = evidence(relative)
    # Relative keys share a scale. Change the profile estimate only when the
    # alternative has a clear lead in duration, repeated use, and cadences.
    if (other_duration >= max(original_duration * 1.25, original_duration + total * 0.045)
            and other_count >= max(2, original_count * 1.10)
            and other_cadence >= 1.5 and other_score >= original_score + 0.055):
        return relative
    return initial


def decode_chords_from_chroma(chroma: np.ndarray, result_data: dict, key_override: str | None = None) -> dict:
    """Decode key and chord segments directly from a precomputed (12, T) chroma matrix."""
    duration = float(result_data.get("duration") or 0)
    if duration <= 0:
        raise ValueError("A positive song duration is required for chord analysis.")
    override = _parse_key(key_override) if key_override else None
    result: dict = {"key": None, "chords": []}
    if override or np.any(chroma.sum(axis=0) > 0.04):
        initial = override or _estimate_key(chroma.sum(axis=1))
        windows = _analysis_windows(result_data, duration)
        chords = _decode(chroma, windows, *initial)
        selected = initial if override else _calibrate_relative_key(initial, chords, duration)
        tonic, mode, name = selected
        if selected != initial:
            chords = _decode(chroma, windows, tonic, mode, name)
        result["key"] = {"tonic": name, "mode": mode, "label": f"{name} {'Maj' if mode == 'major' else 'Min'}"}
        result["chords"] = chords
    return result


def compute_chords_and_key(job_dir: Path, result_data: dict, key_override: str | None = None,
                           *, active_stems: Iterable[str] | None = None,
                           preloaded_stems: dict[str, np.ndarray] | None = None,
                           sample_rate: int = 44100,
                           parallel: bool = True) -> dict:
    """Return key and chord segments, reusing the cache for unchanged audio and beat grid."""
    paths = _stem_paths(job_dir)
    active = None
    filtered_pre = dict(preloaded_stems) if preloaded_stems is not None else None
    if active_stems is not None:
        if isinstance(active_stems, str):
            active_stems = (active_stems,)
        active = {stem.strip().lower() for stem in active_stems}
        allowed = {"vocals", "bass", "other", "guitar", "piano", "drums"}
        if not active <= allowed:
            raise ValueError(f"Unknown source stems: {sorted(active - allowed)}")
        paths = {name: path for name, path in paths.items() if name in active}
        if filtered_pre is not None:
            filtered_pre = {name: arr for name, arr in filtered_pre.items() if name in active}
    duration = float(result_data.get("duration") or 0)
    if duration <= 0:
        raise ValueError("A positive song duration is required for chord analysis.")
    override = _parse_key(key_override) if key_override else None
    grid_data = [duration, result_data.get("beats"), result_data.get("downbeats"), result_data.get("grid"), result_data.get("bpm")]
    grid_digest = hashlib.sha256(json.dumps(grid_data, sort_keys=True).encode("utf-8")).hexdigest()
    fingerprint = {
        "version": _CACHE_VERSION,
        "stems": {name: [path.name, path.stat().st_size, path.stat().st_mtime_ns] for name, path in paths.items()},
        "grid": grid_digest, "override": list(override) if override else None,
        "activeStems": sorted(active) if active is not None else None,
    }
    cache = job_dir / "chords.json"
    if filtered_pre is None:
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if (cached.get("_cache") == fingerprint and "key" in cached
                    and (cached["key"] is None or isinstance(cached["key"], dict))
                    and isinstance(cached.get("chords"), list)):
                return {"key": cached["key"], "chords": cached["chords"]}
        except (OSError, ValueError, AttributeError):
            pass
    chroma = _combined_chroma(paths, duration, preloaded_stems=filtered_pre, sample_rate=sample_rate, parallel=parallel)
    result = {"key": None, "chords": []}
    if override or np.any(chroma.sum(axis=0) > 0.04):
        initial = override or _estimate_key(chroma.sum(axis=1))
        windows = _analysis_windows(result_data, duration)
        chords = _decode(chroma, windows, *initial)
        selected = initial if override else _calibrate_relative_key(initial, chords, duration)
        tonic, mode, name = selected
        if selected != initial:
            chords = _decode(chroma, windows, tonic, mode, name)
        result["key"] = {"tonic": name, "mode": mode, "label": f"{name} {'Maj' if mode == 'major' else 'Min'}"}
        result["chords"] = chords
    if filtered_pre is None:
        try:
            cache.write_text(json.dumps({**result, "_cache": fingerprint}, indent=2), encoding="utf-8")
        except OSError:
            pass
    return result
