"""Install generated playback segments without changing annotations or source bundles."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import pwd
import re
import shutil
import tarfile
import tempfile

STEMS = {"original", "vocals", "drums", "bass", "guitar", "piano", "other"}

def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

def install(archive_path, data, owner=None):
    data = Path(data).resolve(strict=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        if len(members) > 10000 or sum(m.size for m in members) > 512 * 1024 * 1024:
            raise ValueError("Segment archive too large")
        ids = {PurePosixPath(m.name).parts[0] for m in members if PurePosixPath(m.name).parts}
        if len(ids) != 1 or not re.fullmatch("[a-f0-9]{32}", next(iter(ids))):
            raise ValueError("Invalid archive job ID")
        job_id = ids.pop()
        destination = data / job_id
        if destination.is_symlink() or not (destination / "result.json").is_file():
            raise ValueError("Existing imported job required")
        manifest_path = destination / "playback.json"
        if manifest_path.exists() or (destination / "segments").exists():
            raise FileExistsError("Playback assets already installed; preserve existing generation")
        temporary = Path(tempfile.mkdtemp(prefix=".segments-", dir=data))
        try:
            seen = set()
            for member in members:
                parts = PurePosixPath(member.name).parts
                if member.name in seen or not parts or parts[0] != job_id or any(x in (".", "..") for x in parts):
                    raise ValueError("Duplicate or unsafe archive member")
                seen.add(member.name)
                rel = parts[1:]
                if member.isdir() and (not rel or rel == ("segments",) or
                        (len(rel) == 2 and rel[0] == "segments" and rel[1] in STEMS)):
                    continue
                allowed = rel == ("playback.json",) or (len(rel) == 3 and
                    rel[0] == "segments" and rel[1] in STEMS and re.fullmatch(r"[0-9]{4}\.mp3", rel[2]))
                if not member.isfile() or not allowed:
                    raise ValueError("Unexpected archive member")
                target = temporary.joinpath(*rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
            manifest = json.loads((temporary / "playback.json").read_text(encoding="utf-8"))
            result = json.loads((destination / "result.json").read_text(encoding="utf-8"))
            duration = manifest.get("duration")
            sample_rate = manifest.get("sample_rate")
            if (manifest.get("version") != 1 or not isinstance(manifest.get("generation"), str)
                    or not re.fullmatch(r"[a-f0-9]{16,64}", manifest["generation"])
                    or not finite(duration) or abs(duration - result["duration"]) > 1e-6
                    or not isinstance(sample_rate, int) or sample_rate <= 0):
                raise ValueError("Manifest identity/timing mismatch")
            required = {"original"} | {t["instrument"] for t in result["tracks"] if t["available"]}
            tracks = manifest.get("tracks")
            if not isinstance(tracks, dict) or set(tracks) != required or not set(tracks) <= STEMS:
                raise ValueError("Unexpected or incomplete playback tracks")
            expected = {"playback.json"}
            total = 0
            for stem, track in tracks.items():
                cursor = 0.
                segments = track.get("segments")
                if not isinstance(segments, list) or not segments:
                    raise ValueError("Empty segments")
                for index, segment in enumerate(segments):
                    if segment.get("index") != index:
                        raise ValueError("Noncontiguous segment index")
                    start, length, offset, buffer_duration = (segment.get(k) for k in
                        ("start", "duration", "offset", "buffer_duration"))
                    if (not all(finite(x) for x in (start, length, offset, buffer_duration))
                            or abs(start - cursor) > 1e-7 or length <= 0 or offset < 0
                            or offset + length > buffer_duration + 1 / sample_rate):
                        raise ValueError("Invalid sample coverage")
                    cursor = start + length
                    rel = f"segments/{stem}/{index:04d}.mp3"
                    expected.add(rel)
                    path = temporary / rel
                    body = path.read_bytes()
                    if len(body) != segment.get("bytes") or hashlib.sha256(body).hexdigest() != segment.get("sha256"):
                        raise ValueError("Segment integrity failure: " + rel)
                    total += len(body)
                if abs(cursor - duration) > 1e-7:
                    raise ValueError("Incomplete song coverage")
            present = {p.relative_to(temporary).as_posix() for p in temporary.rglob("*") if p.is_file()}
            if present != expected:
                raise ValueError("Manifest/archive file mismatch")
            account = pwd.getpwnam(owner) if owner else None
            for path in [temporary, *temporary.rglob("*")]:
                if account:
                    os.chown(path, account.pw_uid, account.pw_gid)
                path.chmod(0o700 if path.is_dir() else 0o600)
            # The manifest is the visibility switch. All audio is present before it appears.
            os.replace(temporary / "segments", destination / "segments")
            try:
                os.replace(temporary / "playback.json", manifest_path)
            except BaseException:
                os.replace(destination / "segments", temporary / "segments")
                raise
            return {"id": job_id, "generation": manifest["generation"],
                    "tracks": len(tracks), "segment_files": len(expected)-1, "audio_bytes": total}
        finally:
            shutil.rmtree(temporary)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--owner")
    args = parser.parse_args()
    print(json.dumps(install(args.archive, args.data, args.owner)))

if __name__ == "__main__":
    main()
