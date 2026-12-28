"""Read-only job importer and compact transactional edit store."""
from __future__ import annotations
import copy, csv, io, json, math, re, sqlite3, threading
from datetime import datetime, timezone
from pathlib import Path
from .legacy_metadata import normalize_review_event
from typing import Any

JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
AUDIO_STEMS = frozenset({"original", "vocals", "drums", "bass", "guitar", "piano", "other"})
_DROP = object()
RESULT_FIELDS = {"schema_version", "id", "filename", "duration", "sample_rate", "revision", "bpm", "beats", "downbeats", "time_signature", "grid", "tracks", "events", "warnings", "provenance", "waveform", "original_downbeats"}
TRACK_FIELDS = {"instrument", "available", "audio_url", "method", "peaks"}

class MissingResource(Exception):
    pass

class InvalidImport(Exception):
    pass

class RevisionConflict(Exception):
    pass

def _loads(text: str) -> Any:
    def reject(value: str):
        raise ValueError("non-finite JSON")
    return json.loads(text, parse_constant=reject)

def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

def _safe_metadata_text(value: Any):
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.startswith(("/", chr(92))) or text.lower().startswith("file://"):
        return None
    lowered = text.lower()
    if any(marker in lowered for marker in
           ("/home/", "/var/", "/opt/", "/tmp/", "/mnt/", "/srv/", "/root/", "/data/")):
        return None
    for index, char in enumerate(text[:-2]):
        if char.isalpha() and text[index + 1] == ":" and text[index + 2] in ("/", chr(92)):
            return None
    return value

def _safe_provenance(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, child in value.items():
            name = str(key).lower()
            if any(term in name for term in ("path", "directory", "data_dir", "root_dir")):
                continue
            safe = _safe_provenance(child)
            if safe is not _DROP:
                out[key] = safe
        return out
    if isinstance(value, list):
        return [safe for item in value if (safe := _safe_provenance(item)) is not _DROP]
    if isinstance(value, str) and _safe_metadata_text(value) is None:
        return _DROP
    return value

def _basename(value: Any) -> str:
    if not isinstance(value, str) or not value:
        return "audio"
    return value.replace("\\", "/").split("/")[-1] or "audio"

class Store:
    """Imported files stay immutable; only editable fields and compact audit use SQLite."""
    def __init__(self, data_dir: Path | str):
        self.root = Path(data_dir).expanduser().resolve()
        self.database = self.root / ".musicscope-viewer.sqlite3"
        self._schema_lock = threading.Lock()
        self._schema_ready = False
        self._playback_lock = threading.RLock()
        self._playback_cache = {}

    def _connect(self):
        self.root.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.database, timeout=10.0)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=10000")
        if not self._schema_ready:
            with self._schema_lock:
                if not self._schema_ready:
                    db.execute("PRAGMA journal_mode=WAL")
                    db.execute("PRAGMA synchronous=FULL")
                    db.executescript("""
                        CREATE TABLE IF NOT EXISTS results(
                            job_id TEXT PRIMARY KEY, base_json TEXT NOT NULL,
                            revision INTEGER NOT NULL, events_json TEXT NOT NULL,
                            grid_json TEXT NOT NULL, downbeats_json TEXT NOT NULL,
                            time_signature_json TEXT NOT NULL, extras_json TEXT NOT NULL
                        );
                        CREATE TABLE IF NOT EXISTS audit(
                            job_id TEXT NOT NULL, revision INTEGER NOT NULL,
                            created_at TEXT NOT NULL, action TEXT NOT NULL,
                            delta_json TEXT NOT NULL, PRIMARY KEY(job_id, revision),
                            FOREIGN KEY(job_id) REFERENCES results(job_id) ON DELETE CASCADE
                        );
                    """)
                    self._schema_ready = True
        return db

    def _job_dir(self, job_id: str) -> Path:
        if not isinstance(job_id, str) or not JOB_ID_RE.fullmatch(job_id):
            raise MissingResource()
        path = self.root / job_id
        try:
            resolved = path.resolve(strict=True)
            meta = path / "job.json"
            resolved_meta = meta.resolve(strict=True)
        except OSError as exc:
            raise MissingResource() from exc
        if (path.is_symlink() or resolved.parent != self.root or not resolved.is_dir()
            or meta.is_symlink() or resolved_meta.parent != resolved or not resolved_meta.is_file()):
            raise MissingResource()
        return resolved

    def _file(self, folder: Path, filename: str) -> Path:
        allowed = {"job.json", "result.json", "predictions.json",
                   "original.mp3", "vocals.mp3", "drums.mp3", "bass.mp3", "guitar.mp3", "piano.mp3", "other.mp3"}
        if filename not in allowed:
            raise MissingResource()
        path = folder / filename
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise MissingResource() from exc
        if path.is_symlink() or resolved.parent != folder or not resolved.is_file():
            raise MissingResource()
        return resolved

    @staticmethod
    def _read_object(path: Path) -> dict:
        try:
            value = _loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            raise InvalidImport() from exc
        if not isinstance(value, dict):
            raise InvalidImport()
        return value

    def _job(self, folder: Path, job_id: str) -> dict:
        raw = self._read_object(self._file(folder, "job.json"))
        filename = _basename(raw.get("filename"))
        status = raw.get("status")
        if not isinstance(status, str) or status not in {"queued", "running", "complete", "failed"}:
            status = "complete" if (folder / "result.json").is_file() else "failed"
        progress = raw.get("progress", 1.0 if status == "complete" else 0.0)
        if (isinstance(progress, bool) or not isinstance(progress, (int, float))
            or not math.isfinite(float(progress))):
            progress = 1.0 if status == "complete" else 0.0
        stage = _safe_metadata_text(raw.get("stage"))
        error = _safe_metadata_text(raw.get("error"))
        created_at = _safe_metadata_text(raw.get("created_at"))
        return {
            "id": job_id, "filename": filename, "status": status,
            "progress": min(1.0, max(0.0, float(progress))),
            "stage": stage if stage is not None else ("Analysis complete" if status == "complete" else ""),
            "error": error,
            "created_at": created_at or "",
        }

    def list_jobs(self) -> list[dict]:
        out = []
        try:
            candidates = list(self.root.iterdir())
        except OSError:
            return out
        for path in candidates:
            if not path.is_dir() or not JOB_ID_RE.fullmatch(path.name):
                continue
            try:
                folder = self._job_dir(path.name)
                out.append(self._job(folder, path.name))
            except (MissingResource, InvalidImport, OSError):
                continue
        return sorted(out, key=lambda job: job["created_at"], reverse=True)

    def get_job(self, job_id: str) -> dict:
        return self._job(self._job_dir(job_id), job_id)

    def _audio_exists(self, folder: Path, stem: str) -> bool:
        if stem not in AUDIO_STEMS:
            return False
        try:
            self._file(folder, f"{stem}.mp3")
            return True
        except MissingResource:
            return False

    def audio_path(self, job_id: str, stem: str) -> Path:
        if stem not in AUDIO_STEMS:
            raise MissingResource()
        return self._file(self._job_dir(job_id), f"{stem}.mp3")

    def _segment_file(self, folder: Path, stem: str, index: int) -> Path:
        if (stem not in AUDIO_STEMS or isinstance(index, bool) or not isinstance(index, int)
            or index < 0 or index > 9999):
            raise MissingResource()
        segments = folder / "segments"
        stem_dir = segments / stem
        path = stem_dir / f"{index:04d}.mp3"
        try:
            if segments.is_symlink() or stem_dir.is_symlink() or path.is_symlink():
                raise MissingResource()
            resolved_segments = segments.resolve(strict=True)
            resolved_stem = stem_dir.resolve(strict=True)
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise MissingResource() from exc
        if (resolved_segments.parent != folder or not resolved_segments.is_dir()
            or resolved_stem.parent != resolved_segments or not resolved_stem.is_dir()
            or resolved.parent != resolved_stem or not resolved.is_file()):
            raise MissingResource()
        return resolved

    @staticmethod
    def _finite_number(value: Any) -> bool:
        return (not isinstance(value, bool) and isinstance(value, (int, float))
                and math.isfinite(float(value)))

    def _validate_playback(self, folder: Path, job_id: str, path: Path) -> dict:
        if path.stat().st_size > 4 * 1024 * 1024:
            raise InvalidImport()
        manifest = self._read_object(path)
        source = self._read_object(self._file(folder, "result.json"))
        if source.get("id") != job_id or not isinstance(source.get("tracks"), list):
            raise InvalidImport()
        source_duration = source.get("duration")
        if not self._finite_number(source_duration) or source_duration <= 0:
            raise InvalidImport()

        version = manifest.get("version")
        generation = manifest.get("generation")
        segment_seconds = manifest.get("segment_seconds")
        sample_rate = manifest.get("sample_rate")
        duration = manifest.get("duration")
        tracks = manifest.get("tracks")
        if (isinstance(version, bool) or version != 1
            or not isinstance(generation, str) or not re.fullmatch(r"[a-f0-9]{16,64}", generation)
            or not self._finite_number(segment_seconds) or float(segment_seconds) != 4.0
            or isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate != 44100
            or not self._finite_number(duration) or duration <= 0 or duration > 86400
            or not math.isclose(float(duration), float(source_duration), rel_tol=0, abs_tol=1e-7)
            or not isinstance(tracks, dict) or not tracks or len(tracks) > len(AUDIO_STEMS)):
            raise InvalidImport()

        required_stems = {"original"}
        for track in source["tracks"]:
            if not isinstance(track, dict):
                raise InvalidImport()
            instrument = track.get("instrument")
            if instrument not in AUDIO_STEMS:
                raise InvalidImport()
            if instrument != "original" and track.get("available") is True:
                required_stems.add(instrument)
        if set(tracks) != required_stems or not set(tracks) <= AUDIO_STEMS:
            raise InvalidImport()

        public_tracks = {}
        for stem, track in tracks.items():
            if not isinstance(track, dict) or not isinstance(track.get("segments"), list):
                raise InvalidImport()
            segments = track["segments"]
            max_segments = math.ceil(float(duration) / float(segment_seconds)) + 1
            if not segments or len(segments) > min(max_segments, 10000):
                raise InvalidImport()
            cursor = 0.0
            public_segments = []
            for expected_index, segment in enumerate(segments):
                if not isinstance(segment, dict):
                    raise InvalidImport()
                index = segment.get("index")
                start = segment.get("start")
                length = segment.get("duration")
                offset = segment.get("offset")
                buffer_duration = segment.get("buffer_duration")
                byte_count = segment.get("bytes")
                if (isinstance(index, bool) or not isinstance(index, int) or index != expected_index or index > 9999
                    or not all(self._finite_number(value) for value in
                               (start, length, offset, buffer_duration))
                    or isinstance(byte_count, bool) or not isinstance(byte_count, int)
                    or byte_count <= 0 or byte_count > 64 * 1024 * 1024
                    or not math.isclose(float(start), cursor, rel_tol=0, abs_tol=1e-7)
                    or length <= 0 or length > float(segment_seconds) + 1e-7
                    or start < 0 or start + length > duration + 1e-7
                    or offset < 0 or buffer_duration <= 0
                    or buffer_duration > float(segment_seconds) + 1.0
                    or offset + length > buffer_duration + 1.0 / sample_rate):
                    raise InvalidImport()
                audio_path = self._segment_file(folder, stem, index)
                if audio_path.stat().st_size != byte_count:
                    raise InvalidImport()
                public_segments.append({
                    "index": index,
                    "start": float(start),
                    "duration": float(length),
                    "offset": float(offset),
                    "buffer_duration": float(buffer_duration),
                    "url": f"/api/jobs/{job_id}/audio/{stem}/segments/{index}",
                    "bytes": byte_count,
                })
                cursor = float(start) + float(length)
            if not math.isclose(cursor, float(duration), rel_tol=0, abs_tol=1e-7):
                raise InvalidImport()
            public_tracks[stem] = {"segments": public_segments}
        return {
            "version": 1,
            "generation": generation,
            "segment_seconds": 4.0,
            "sample_rate": 44100,
            "duration": float(duration),
            "tracks": public_tracks,
        }

    def playback_manifest(self, job_id: str, expected_duration: float | None = None) -> dict | None:
        folder = self._job_dir(job_id)
        path = folder / "playback.json"
        try:
            if path.is_symlink():
                raise MissingResource()
            resolved = path.resolve(strict=True)
            if resolved.parent != folder or not resolved.is_file():
                raise MissingResource()
            stat = resolved.stat()
        except FileNotFoundError:
            with self._playback_lock:
                self._playback_cache.pop(job_id, None)
            return None
        except MissingResource:
            with self._playback_lock:
                self._playback_cache.pop(job_id, None)
            return None
        except OSError:
            return None
        signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        with self._playback_lock:
            cached = self._playback_cache.get(job_id)
        if cached is not None and cached[0] == signature:
            manifest = copy.deepcopy(cached[1])
        else:
            try:
                manifest = self._validate_playback(folder, job_id, resolved)
                after = resolved.stat()
                if (after.st_mtime_ns, after.st_size, after.st_ino) != signature:
                    with self._playback_lock:
                        self._playback_cache.pop(job_id, None)
                    return None
            except (InvalidImport, MissingResource, OSError, ValueError, TypeError, KeyError, OverflowError):
                manifest = None
            with self._playback_lock:
                self._playback_cache[job_id] = (signature, copy.deepcopy(manifest))
        if (manifest is not None and expected_duration is not None
            and (not self._finite_number(expected_duration)
                 or not math.isclose(manifest["duration"], float(expected_duration), rel_tol=0, abs_tol=1e-7))):
            return None
        return copy.deepcopy(manifest) if manifest is not None else None

    def playback_segment_path(self, job_id: str, stem: str, index: int) -> Path:
        manifest = self.playback_manifest(job_id)
        if manifest is None or stem not in manifest["tracks"]:
            raise MissingResource()
        segment = next(
            (item for item in manifest["tracks"][stem]["segments"] if item["index"] == index),
            None,
        )
        if segment is None:
            raise MissingResource()
        folder = self._job_dir(job_id)
        path = self._segment_file(folder, stem, index)
        try:
            if path.stat().st_size != segment["bytes"]:
                with self._playback_lock:
                    self._playback_cache.pop(job_id, None)
                raise MissingResource()
        except OSError as exc:
            with self._playback_lock:
                self._playback_cache.pop(job_id, None)
            raise MissingResource() from exc
        return path

    def has_full_audio(self, job_id: str, stem: str) -> bool:
        try:
            self.audio_path(job_id, stem)
            return True
        except MissingResource:
            return False

    def _projection(self, folder: Path, job_id: str):
        job = self._job(folder, job_id)
        if job["status"] != "complete":
            raise MissingResource()
        result = self._read_object(self._file(folder, "result.json"))
        version = result.get("schema_version")
        if (result.get("id") != job_id or isinstance(version, bool)
            or not isinstance(version, int) or version != 1
            or not isinstance(result.get("events"), list)
            or not isinstance(result.get("beats"), list)
            or not isinstance(result.get("grid"), dict)
            or not isinstance(result.get("tracks"), list)):
            raise InvalidImport()
        revision = result.get("revision", 0)
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise InvalidImport()
        # Only return fields defined by the result contract. Unknown imported
        # keys can contain local paths and are not part of the viewer API.
        base = {key: copy.deepcopy(value) for key, value in result.items()
                if key in RESULT_FIELDS}
        base["filename"] = job["filename"]
        base["revision"] = revision
        provenance = _safe_provenance(base.get("provenance", {}))
        warnings = _safe_provenance(base.get("warnings", []))
        events = _safe_provenance(base["events"])
        base["provenance"] = provenance if isinstance(provenance, dict) else {}
        base["warnings"] = warnings if isinstance(warnings, list) else []
        base["events"] = events if isinstance(events, list) else []
        grid = base["grid"]
        base["grid"] = {key: grid[key] for key in ("beats_per_bar", "first_downbeat_index", "source")
                        if key in grid}
        tracks = []
        for track in base["tracks"]:
            if not isinstance(track, dict) or track.get("instrument") not in {
                "vocals", "drums", "bass", "guitar", "piano", "other"
            }:
                raise InvalidImport()
            item = {key: track[key] for key in TRACK_FIELDS if key in track}
            stem = item.get("instrument")
            item["available"] = bool(item.get("available")) and self._audio_exists(folder, stem)
            item["audio_url"] = f"/api/jobs/{job_id}/audio/{stem}" if item["available"] else None
            tracks.append(item)
        base["tracks"] = tracks
        downbeats = base.get("downbeats", [])
        if not isinstance(downbeats, list):
            raise InvalidImport()
        extras = {}
        if "original_downbeats" in base:
            extras["original_downbeats"] = base["original_downbeats"]
        return base, {
            "revision": revision, "events": base["events"], "grid": base["grid"],
            "downbeats": downbeats, "time_signature": base.get("time_signature"),
            "extras": extras,
        }

    def _ensure_imported(self, job_id: str):
        with self._connect() as db:
            if db.execute("SELECT 1 FROM results WHERE job_id=?", (job_id,)).fetchone():
                return
        folder = self._job_dir(job_id)
        base, state = self._projection(folder, job_id)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            # An existing edited row always wins over a repeated import.
            db.execute("""INSERT OR IGNORE INTO results
                (job_id,base_json,revision,events_json,grid_json,downbeats_json,
                 time_signature_json,extras_json) VALUES(?,?,?,?,?,?,?,?)""", (
                job_id, _dumps(base), state["revision"], _dumps(state["events"]),
                _dumps(state["grid"]), _dumps(state["downbeats"]),
                _dumps(state["time_signature"]), _dumps(state["extras"]),
            ))
            db.commit()

    @staticmethod
    def _assemble(row):
        value = _loads(row["base_json"])
        value["revision"] = row["revision"]
        value["events"] = [
            normalize_review_event(event) if isinstance(event, dict) else event
            for event in _loads(row["events_json"])
        ]
        value["grid"] = _loads(row["grid_json"])
        value["downbeats"] = _loads(row["downbeats_json"])
        value["time_signature"] = _loads(row["time_signature_json"])
        value.update(_loads(row["extras_json"]))
        return value

    def result(self, job_id: str) -> dict:
        self._ensure_imported(job_id)
        with self._connect() as db:
            row = db.execute("SELECT * FROM results WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise MissingResource()
        return self._assemble(row)

    def mutate(self, job_id: str, revision: int, action: str, change) -> dict:
        self._ensure_imported(job_id)
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM results WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise MissingResource()
            value = self._assemble(row)
            if value["revision"] != revision:
                raise RevisionConflict()
            delta = change(value)
            value["revision"] = revision + 1
            extras = {}
            if "original_downbeats" in value:
                extras["original_downbeats"] = value["original_downbeats"]
            db.execute("""UPDATE results SET revision=?,events_json=?,grid_json=?,
                downbeats_json=?,time_signature_json=?,extras_json=? WHERE job_id=?""", (
                revision + 1, _dumps(value["events"]), _dumps(value["grid"]),
                _dumps(value["downbeats"]), _dumps(value.get("time_signature")),
                _dumps(extras), job_id,
            ))
            db.execute("""INSERT INTO audit(job_id,revision,created_at,action,delta_json)
                VALUES(?,?,?,?,?)""", (
                job_id, revision + 1, datetime.now(timezone.utc).isoformat(),
                action, _dumps(delta),
            ))
            db.commit()
            return value
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def export_csv(result: dict) -> str:
        output = io.StringIO(newline="")
        fields = ["id","timestamp","duration","instrument","event_type","bar","beat",
                  "subdivision","confidence","confidence_kind","verified","review_status","source",
                  "method","original_timestamp","original_json"]
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for event in result["events"]:
            if isinstance(event, dict):
                event = normalize_review_event(event)
            row = {key: event.get(key) for key in fields if key in event}
            position = event.get("beat_position") or {}
            row.update({key: position.get(key) for key in ("bar","beat","subdivision")})
            original = event.get("original")
            row["original_timestamp"] = (
                original.get("timestamp") if isinstance(original, dict) else event["timestamp"]
            )
            row["original_json"] = (
                json.dumps(original, ensure_ascii=False, allow_nan=False)
                if isinstance(original, dict) else ""
            )
            writer.writerow(row)
        return output.getvalue()
