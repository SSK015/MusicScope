import csv
import io
import json
import os
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from musicscope_viewer.app import create_app

JOB_ID = "a" * 32
EVENT_ID = "1" * 32
SECOND_EVENT_ID = "2" * 32
ORIGIN = {"Origin": "http://testserver"}

@pytest.fixture
def seeded(tmp_path):
    data = tmp_path / "data"
    folder = data / JOB_ID
    folder.mkdir(parents=True)
    (folder / "job.json").write_text(json.dumps({
        "id": JOB_ID, "filename": "C:\\private\\demo.mp3", "status": "complete",
        "progress": 1, "stage": str(folder / "stage"), "error": f"failed at {folder / 'error'}", "created_at": "2026-01-01T00:00:00Z",
        "input_path": str(folder / "secret"),
    }), encoding="utf-8")
    event = {
        "id": EVENT_ID, "timestamp": 1.0, "duration": 0.1, "instrument": "drums",
        "event_type": "kick", "beat_position": {"bar": None, "beat": None, "subdivision": 0.0},
        "confidence": 0.91, "confidence_kind": "model", "verified": False, "source": "model",
        "original": None, "method": "cnn",
    }
    simultaneous = {
        "id": SECOND_EVENT_ID, "timestamp": 1.0, "duration": 0.2, "instrument": "bass",
        "event_type": "activity", "beat_position": {"bar": None, "beat": None, "subdivision": 0.0},
        "confidence": None, "confidence_kind": "none", "verified": False, "source": "heuristic",
        "original": None, "method": "stem-energy-v1",
    }
    tracks = []
    for instrument in ("vocals", "drums", "bass", "guitar", "piano", "other"):
        tracks.append({
            "instrument": instrument, "available": True,
            "audio_url": f"/old/{instrument}.wav", "method": "imported", "peaks": [0.1, 0.5], "asset_path": str(folder / "raw-stem"),
        })
    result = {
        "schema_version": 1, "id": JOB_ID, "filename": "C:\\private\\demo.mp3",
        "duration": 5.0, "sample_rate": 44100, "revision": 0, "bpm": 60.0,
        "beats": [0.0, 1.0, 2.0, 3.0, 4.0], "downbeats": [0.0], "time_signature": None,
        "grid": {"beats_per_bar": None, "first_downbeat_index": None, "source": "unknown"},
        "tracks": tracks, "events": [event, simultaneous], "warnings": ["source at /var/lib/musicscope/data/raw"],
        "raw_directory": str(folder),
        "provenance": {"root_path": str(folder), "input_path": str(folder / "original.mp3"),
                       "model_artifacts": {"demucs": {"sha256": "abc"}}},
        "waveform": [0.123456] * 150000,
    }
    result_bytes = json.dumps(result, ensure_ascii=False).encode()
    (folder / "result.json").write_bytes(result_bytes)
    (folder / "predictions.json").write_bytes(result_bytes)
    for stem in ("original", "vocals", "drums", "bass", "other"):
        (folder / f"{stem}.mp3").write_bytes(b"0123456789")
    app = create_app(
        data,
        tmp_path / "missing-frontend",
        allowed_origins=(
            "https://viewer.example.com",
            "https://musicscope.example.com",
        ),
    )
    client = TestClient(app)
    return {"data": data, "folder": folder, "client": client,
            "app": app, "result_bytes": result_bytes}

def test_health_disabled_upload_and_host_origin_boundary(seeded):
    client = seeded["client"]
    health = client.get("/api/health").json()
    assert health["mode"] == "viewer"
    assert health["inference_enabled"] is False
    assert health["device"]["cuda"] is False
    assert health["capabilities"] == {"separators": [], "drum_backends": []}
    assert health["capabilities"]["separators"].__class__ is list
    assert health["capabilities"]["drum_backends"].__class__ is list
    upload = client.post("/api/jobs", files={"file": ("bad.mp3", b"not saved", "audio/mpeg")})
    assert upload.status_code == 405
    assert client.get("/api/health", headers={"Host": "evil.example"}).status_code == 400
    denied = client.patch(
        f"/api/jobs/{JOB_ID}/events/{EVENT_ID}",
        json={"revision": 0, "verified": True},
    )
    assert denied.status_code == 403
    denied = client.patch(
        f"/api/jobs/{JOB_ID}/events/{EVENT_ID}",
        json={"revision": 0, "verified": True},
        headers={"Origin": "https://evil.example"},
    )
    assert denied.status_code == 403
    allowed = client.patch(
        f"/api/jobs/{JOB_ID}/events/{EVENT_ID}",
        json={"revision": 0, "verified": True},
        headers={"Origin": "https://viewer.example.com", "Host": "viewer.example.com"},
    )
    assert allowed.status_code == 200
    assert allowed.json()["revision"] == 1
    assert not any((seeded["data"] / child).is_dir()
                   for child in ("bad.mp3", "upload", "uploads"))


def test_new_public_host_get_edit_and_origin_boundary(seeded):
    host = "musicscope.example.com"
    client = seeded["client"]

    health = client.get("/api/health", headers={"Host": host})
    assert health.status_code == 200
    assert health.json()["mode"] == "viewer"

    edited = client.patch(
        f"/api/jobs/{JOB_ID}/events/{EVENT_ID}",
        json={"revision": 0, "verified": True},
        headers={"Host": f"{host}:443", "Origin": f"https://{host}"},
    )
    assert edited.status_code == 200
    assert edited.json()["revision"] == 1

    hostile_port = client.get(
        "/api/health", headers={"Host": f"{host}:444"}
    )
    assert hostile_port.status_code == 400

    cross_host_origin = client.patch(
        f"/api/jobs/{JOB_ID}/events/{EVENT_ID}",
        json={"revision": 0, "verified": False},
        headers={
            "Host": host,
            "Origin": "https://viewer.example.com",
        },
    )
    assert cross_host_origin.status_code == 403

def test_import_is_read_only_safe_and_projects_mp3_urls(seeded):
    client = seeded["client"]
    before_result = (seeded["folder"] / "result.json").read_bytes()
    before_predictions = (seeded["folder"] / "predictions.json").read_bytes()
    response = client.get(f"/api/jobs/{JOB_ID}/result")
    assert response.status_code == 200
    value = response.json()
    assert value["filename"] == "demo.mp3"
    assert len(value["events"]) == 2
    assert value["events"][0]["confidence"] == 0.91
    assert value["tracks"][0]["audio_url"] == f"/api/jobs/{JOB_ID}/audio/vocals"
    assert value["tracks"][3]["available"] is False
    assert value["tracks"][3]["audio_url"] is None
    assert str(seeded["data"]) not in response.text
    assert "root_path" not in response.text
    assert "input_path" not in response.text
    jobs = client.get("/api/jobs").json()
    assert jobs[0]["filename"] == "demo.mp3"
    assert "input_path" not in jobs[0]
    assert str(seeded["data"]) not in json.dumps(jobs)
    assert jobs[0]["stage"] == "Analysis complete"
    assert jobs[0]["error"] is None
    assert "raw_directory" not in response.json()
    changed = client.patch(
        f"/api/jobs/{JOB_ID}/events/{EVENT_ID}",
        json={"revision": 0, "timestamp": 1.25, "event_type": "snare"},
        headers=ORIGIN,
    )
    assert changed.status_code == 200
    edited = next(event for event in changed.json()["events"] if event["id"] == EVENT_ID)
    assert edited["timestamp"] == 1.25
    assert edited["confidence"] is None
    assert edited["confidence_kind"] == "none"
    assert edited["verified"] is False
    assert edited["source"] == "human"
    assert edited["original"]["timestamp"] == 1.0
    assert edited["original"]["confidence"] == 0.91
    assert edited["beat_position"] == {"bar": None, "beat": None, "subdivision": 0.25}
    assert (seeded["folder"] / "result.json").read_bytes() == before_result
    assert (seeded["folder"] / "predictions.json").read_bytes() == before_predictions

def test_revision_conflict_recovery_and_compact_audit(seeded):
    client = seeded["client"]
    first = client.patch(
        f"/api/jobs/{JOB_ID}/events/{EVENT_ID}",
        json={"revision": 0, "verified": True}, headers=ORIGIN,
    )
    assert first.status_code == 200
    stale = client.patch(
        f"/api/jobs/{JOB_ID}/events/{EVENT_ID}",
        json={"revision": 0, "event_type": "snare"}, headers=ORIGIN,
    )
    assert stale.status_code == 409
    assert client.get(f"/api/jobs/{JOB_ID}/result").json()["revision"] == 1
    with sqlite3.connect(seeded["data"] / ".musicscope-viewer.sqlite3") as db:
        rows = db.execute("SELECT action, delta_json FROM audit WHERE job_id=?", (JOB_ID,)).fetchall()
        base_size = db.execute("SELECT length(base_json) FROM results WHERE job_id=?", (JOB_ID,)).fetchone()[0]
    assert len(rows) == 1
    action, delta = rows[0]
    assert action == "edit_event"
    assert len(delta.encode()) < 10000
    assert "waveform" not in delta
    assert base_size > 500000
    reopened = TestClient(create_app(seeded["data"], seeded["data"] / "no-frontend"))
    recovered = reopened.get(f"/api/jobs/{JOB_ID}/result").json()
    assert recovered["revision"] == 1
    assert next(event for event in recovered["events"] if event["id"] == EVENT_ID)["verified"] is True
    reopened.get("/api/jobs")
    assert reopened.get(f"/api/jobs/{JOB_ID}/result").json()["revision"] == 1

def test_mutation_validation_and_rollback(seeded):
    client = seeded["client"]
    url = f"/api/jobs/{JOB_ID}/events/{EVENT_ID}"
    assert client.patch(url, json={"revision":0,"timestamp":5.0}, headers=ORIGIN).status_code == 422
    assert client.patch(url, json={"revision":0,"timestamp":4.95,"duration":0.06}, headers=ORIGIN).status_code == 422
    assert client.patch(url, json={"revision":0,"timestamp":None}, headers=ORIGIN).status_code == 422
    assert client.patch(url, json={"revision":0,"verified":True,"unexpected":1}, headers=ORIGIN).status_code == 422
    malformed = client.patch(url, content=b"{broken",
        headers={**ORIGIN,"Content-Type":"application/json"})
    assert malformed.status_code == 422
    assert client.get(f"/api/jobs/{JOB_ID}/result").json()["revision"] == 0

def test_grid_create_delete_and_simultaneous_events(seeded):
    client = seeded["client"]
    grid = client.put(f"/api/jobs/{JOB_ID}/grid",
        json={"revision":0,"beats_per_bar":3,"first_downbeat_index":0}, headers=ORIGIN)
    assert grid.status_code == 200
    value = grid.json()
    assert value["grid"] == {"beats_per_bar":3,"first_downbeat_index":0,"source":"human"}
    assert value["time_signature"] == "3/4"
    assert value["downbeats"] == [0.0,3.0]
    assert value["original_downbeats"] == [0.0]
    model = next(event for event in value["events"] if event["id"] == EVENT_ID)
    assert model["beat_position"] == {"bar":1,"beat":2,"subdivision":0.0}
    assert model["confidence"] == 0.91
    assert model["original"]["timestamp"] == 1.0
    created = client.post(f"/api/jobs/{JOB_ID}/events",
        json={"revision":1,"timestamp":1.0,"duration":0.0,"instrument":"drums","event_type":"kick"},
        headers=ORIGIN)
    assert created.status_code == 200
    value = created.json()
    same_time = [event for event in value["events"] if event["timestamp"] == 1.0]
    assert len(same_time) == 3
    new = next(event for event in same_time if event["source"] == "human" and event["method"] == "manual")
    assert new["original"] is None and new["confidence"] is None
    assert new["review_status"] == "unreviewed"
    stale = client.delete(f"/api/jobs/{JOB_ID}/events/{new['id']}?revision=1", headers=ORIGIN)
    assert stale.status_code == 409
    deleted = client.delete(f"/api/jobs/{JOB_ID}/events/{new['id']}?revision=2", headers=ORIGIN)
    assert deleted.status_code == 200 and deleted.json()["revision"] == 3
    assert len([event for event in deleted.json()["events"] if event["timestamp"] == 1.0]) == 2

def test_mp3_ranges_and_fixed_path_boundary(seeded):
    client = seeded["client"]
    base = f"/api/jobs/{JOB_ID}/audio/original"
    partial = client.get(base, headers={"Range":"bytes=2-5"})
    assert partial.status_code == 206 and partial.content == b"2345"
    assert partial.headers["content-type"] == "audio/mpeg"
    assert partial.headers["content-range"] == "bytes 2-5/10"
    assert client.get(base, headers={"Range":"bytes=-3"}).content == b"789"
    invalid = client.get(base, headers={"Range":"bytes=20-"})
    assert invalid.status_code == 416
    assert invalid.headers["content-range"] == "bytes */10"
    assert client.get(f"/api/jobs/{JOB_ID}/audio/job.json").status_code == 404
    assert client.get("/api/jobs/not-a-hex-id/result").status_code == 404
    traversal = client.get(f"/api/jobs/{JOB_ID}/audio/%2e%2e%2Fjob.json")
    assert traversal.status_code in (404,422)
    assert str(seeded["data"]) not in traversal.text

def test_exports_keep_original_scores_and_simultaneous_rows(seeded):
    client = seeded["client"]
    edited = client.patch(f"/api/jobs/{JOB_ID}/events/{EVENT_ID}",
        json={"revision":0,"timestamp":1.25}, headers=ORIGIN)
    assert edited.status_code == 200
    response = client.get(f"/api/jobs/{JOB_ID}/export?format=csv")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
    assert len(rows) == 2
    row = next(item for item in rows if item["id"] == EVENT_ID)
    assert row["confidence"] == "" and row["original_timestamp"] == "1.0"
    original = json.loads(row["original_json"])
    assert original["confidence"] == 0.91 and original["timestamp"] == 1.0
    exported = client.get(f"/api/jobs/{JOB_ID}/export?format=json")
    assert exported.status_code == 200
    assert next(event for event in exported.json()["events"] if event["id"] == EVENT_ID)["original"]["confidence"] == 0.91

def test_symlinked_job_cannot_escape_import_root(seeded, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "job.json").write_text('{"status":"complete"}', encoding="utf-8")
    link_id = "b" * 32
    try:
        os.symlink(outside, seeded["data"] / link_id, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable in this environment")
    response = seeded["client"].get(f"/api/jobs/{link_id}")
    assert response.status_code == 404
    assert str(outside) not in response.text


def test_optional_guitar_and_piano_mp3_stems(seeded):
    for stem in ("guitar", "piano"):
        (seeded["folder"] / f"{stem}.mp3").write_bytes((stem + "-track").encode())
    result = seeded["client"].get(f"/api/jobs/{JOB_ID}/result").json()
    for stem in ("guitar", "piano"):
        track = next(item for item in result["tracks"] if item["instrument"] == stem)
        assert track["available"] is True
        assert track["audio_url"] == f"/api/jobs/{JOB_ID}/audio/{stem}"
        response = seeded["client"].get(
            track["audio_url"], headers={"Range": "bytes=0-3"}
        )
        assert response.status_code == 206
        assert response.headers["content-type"] == "audio/mpeg"
        assert response.content == (stem + "-track").encode()[:4]

PLAYBACK_STEMS = ("original", "vocals", "drums", "bass", "guitar", "piano", "other")

def add_playback(seeded, *, gap=False):
    tracks = {}
    for stem in PLAYBACK_STEMS:
        segments = []
        for index, start, duration, offset, buffer_duration in (
            (0, 0.0, 4.0, 0.0, 4.01),
            (1, 4.0 if not gap else 4.25, 1.0, 0.02, 1.04),
        ):
            body = f"{stem}-segment-{index}".encode()
            target = seeded["folder"] / "segments" / stem / f"{index:04d}.mp3"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
            segments.append({
                "index": index, "start": start, "duration": duration,
                "offset": offset, "buffer_duration": buffer_duration,
                "bytes": len(body), "sha256": "private-hash-to-strip",
                "url": "/private/raw/path/should-not-be-used",
            })
        tracks[stem] = {"segments": segments, "source_path": "/private/segments"}
    manifest = {
        "version": 1, "generation": "a" * 32, "segment_seconds": 4,
        "sample_rate": 44100, "duration": 5.0, "tracks": tracks,
        "data_dir": "/private/raw/data",
    }
    (seeded["folder"] / "playback.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return manifest

def test_playback_projection_ranges_and_annotation_isolation(seeded):
    manifest = add_playback(seeded)
    before_source = (seeded["folder"] / "result.json").read_bytes()
    for stem in ("drums", "guitar", "piano", "other"):
        (seeded["folder"] / f"{stem}.mp3").unlink(missing_ok=True)

    response = seeded["client"].get(f"/api/jobs/{JOB_ID}/result")
    assert response.status_code == 200
    result = response.json()
    playback = result["playback"]
    assert playback["version"] == 1
    assert playback["generation"] == "a" * 32
    assert playback["segment_seconds"] == 4
    assert playback["sample_rate"] == 44100
    assert playback["duration"] == 5
    assert set(playback["tracks"]) == set(PLAYBACK_STEMS)
    segment = playback["tracks"]["drums"]["segments"][0]
    assert segment["url"] == f"/api/jobs/{JOB_ID}/audio/drums/segments/0"
    assert set(segment) == {
        "index", "start", "duration", "offset", "buffer_duration", "url", "bytes"
    }
    assert segment["bytes"] == manifest["tracks"]["drums"]["segments"][0]["bytes"]
    assert "/private/" not in response.text
    drums = next(track for track in result["tracks"] if track["instrument"] == "drums")
    assert drums["available"] is True
    assert drums["audio_url"] is None

    partial = seeded["client"].get(
        segment["url"], headers={"Range": "bytes=1-5"}
    )
    assert partial.status_code == 206
    assert partial.headers["content-type"] == "audio/mpeg"
    assert partial.headers["content-range"] == f"bytes 1-5/{segment['bytes']}"
    assert partial.content == b"rums-"

    # A result read injects playback without persisting it or consuming a revision.
    with sqlite3.connect(seeded["data"] / ".musicscope-viewer.sqlite3") as db:
        revision = db.execute("SELECT revision FROM results WHERE job_id=?", (JOB_ID,)).fetchone()[0]
        base = db.execute("SELECT base_json FROM results WHERE job_id=?", (JOB_ID,)).fetchone()[0]
        audit = db.execute("SELECT count(*) FROM audit WHERE job_id=?", (JOB_ID,)).fetchone()[0]
    assert revision == 0 and audit == 0
    assert '"playback"' not in base
    assert (seeded["folder"] / "result.json").read_bytes() == before_source

    edited = seeded["client"].patch(
        f"/api/jobs/{JOB_ID}/events/{EVENT_ID}",
        json={"revision": 0, "verified": True}, headers=ORIGIN,
    )
    assert edited.status_code == 200
    assert edited.json()["revision"] == 1
    assert edited.json()["playback"]["generation"] == "a" * 32
    with sqlite3.connect(seeded["data"] / ".musicscope-viewer.sqlite3") as db:
        row = db.execute("SELECT revision, base_json FROM results WHERE job_id=?", (JOB_ID,)).fetchone()
        audit_count = db.execute("SELECT count(*) FROM audit WHERE job_id=?", (JOB_ID,)).fetchone()[0]
    assert row[0] == 1 and audit_count == 1
    assert '"playback"' not in row[1]
    assert seeded["client"].get(f"/api/jobs/{JOB_ID}/result").json()["revision"] == 1

def test_invalid_playback_coverage_and_path_are_not_served(seeded, tmp_path):
    add_playback(seeded, gap=True)
    result = seeded["client"].get(f"/api/jobs/{JOB_ID}/result")
    assert result.status_code == 200
    assert "playback" not in result.json()
    denied = seeded["client"].get(
        f"/api/jobs/{JOB_ID}/audio/drums/segments/0"
    )
    assert denied.status_code == 404

    # A symlink in a valid-looking manifest path invalidates playback and cannot
    # make the endpoint serve a file outside the job directory.
    (seeded["folder"] / "playback.json").unlink()
    add_playback(seeded)
    outside = tmp_path / "outside.mp3"
    outside.write_bytes(b"drums-segment-0")
    segment = seeded["folder"] / "segments" / "drums" / "0000.mp3"
    segment.unlink()
    try:
        os.symlink(outside, segment)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable in this environment")
    invalid = seeded["client"].get(f"/api/jobs/{JOB_ID}/result")
    assert invalid.status_code == 200
    assert "playback" not in invalid.json()
    assert seeded["client"].get(
        f"/api/jobs/{JOB_ID}/audio/drums/segments/0"
    ).status_code == 404
    assert str(outside) not in invalid.text

def test_playback_segment_rejects_stale_length(seeded):
    add_playback(seeded)
    result = seeded["client"].get(f"/api/jobs/{JOB_ID}/result").json()
    url = result["playback"]["tracks"]["drums"]["segments"][0]["url"]
    segment = seeded["folder"] / "segments" / "drums" / "0000.mp3"
    segment.write_bytes(b"replaced-with-wrong-size")
    stale = seeded["client"].get(url, headers={"Range": "bytes=0-2"})
    assert stale.status_code == 404
    after = seeded["client"].get(f"/api/jobs/{JOB_ID}/result").json()
    assert "playback" not in after


COMPAT_LEGACY_WARNINGS = [
    "\u6240\u6709\u81ea\u52a8\u4e8b\u4ef6\u5747\u4e3a\u672a\u9a8c\u8bc1\u9884\u6d4b\uff1b\u6a21\u578b\u5206\u6570\u672a\u7ecf\u6982\u7387\u6821\u51c6\uff0c\u4e0d\u80fd\u76f4\u63a5\u4f5c\u4e3a Ground Truth\u3002",
    "\u4eba\u58f0\u4e0e\u65cb\u5f8b\u4e50\u5668\u533a\u95f4\u662f\u5206\u79bb\u97f3\u8f68\u7684\u80fd\u91cf\u6d3b\u52a8\u68c0\u6d4b\uff0c\u53ef\u80fd\u542b\u4e32\u97f3\uff1b\u4e0d\u662f\u6b4c\u8bcd\u3001\u4e50\u53e5\u6216\u97f3\u7b26\u8f6c\u5f55\u3002",
    "\u9f13\u6a21\u578b\u53ea\u8f93\u51fa Kick / Snare / Hi-hat\uff1b\u5f00\u95ed\u9572\u3001Crash\u3001Ride\u3001Toms \u5c1a\u672a\u81ea\u52a8\u5206\u7c7b\u3002",
    "\u9f13\u4e8b\u4ef6 duration \u8868\u793a\u6a21\u578b\u6fc0\u6d3b\u6301\u7eed\u65f6\u95f4\uff0c\u4e0d\u662f\u9f13\u4ef6\u5b9e\u9645\u4f59\u97f3\u957f\u5ea6\u3002",
    "BPM \u53d6\u76f8\u90bb\u62cd\u70b9\u95f4\u9694\u7684\u4e2d\u4f4d\u6570\uff0c\u53ef\u80fd\u6709\u534a\u901f/\u500d\u901f\u6b67\u4e49\uff1b\u9700\u8bd5\u542c\u786e\u8ba4\u3002",
    "\u65e0\u6cd5\u786e\u5b9a\u56fa\u5b9a\u62cd\u53f7\u4e0e\u5b8c\u6574\u5c0f\u8282\u7f51\u683c\uff1b\u8bf7\u8bd5\u542c\u540e\u624b\u52a8\u8bbe\u7f6e\uff0c\u81ea\u52a8\u5f3a\u62cd\u4ecd\u4fdd\u7559\u3002",
    "\u56db\u8f68\u6a21\u578b\u672a\u72ec\u7acb\u5206\u79bb Guitar / Piano\uff1b\u4e24\u8005\u53ef\u80fd\u6df7\u5728 Other \u4e2d\u3002",
    "\u516d\u8f68 Demucs \u4e3a\u5b9e\u9a8c\u6a21\u578b\uff0c\u5c24\u5176 Piano \u53ef\u80fd\u6709\u4e25\u91cd\u4e32\u97f3\u548c\u4f2a\u5f71\u3002",
    "\u5f53\u524d\u9f13\u70b9\u4f7f\u7528\u9891\u8c31\u89c4\u5219\u57fa\u7ebf\uff1b\u9f13\u4ef6\u6807\u7b7e\u53ef\u80fd\u9519\u8bef\uff0cconfidence \u4e3a\u542f\u53d1\u5f0f\u5206\u6570\u3002",
]
COMPAT_ENGLISH_WARNINGS = [
    "All automatic events are unverified predictions. Model scores are not probability-calibrated and must not be treated directly as ground truth.",
    "Vocal and melodic-instrument intervals are energy-based activity detections on separated stems and may include bleed; they are not lyrics, phrases, or note transcriptions.",
    "The drum model outputs only Kick / Snare / Hi-hat; open and closed hi-hats, Crash, Ride, and Toms are not yet classified automatically.",
    "Drum-event duration is the model activation duration, not the actual decay length of the drum hit.",
    "BPM is based on the median interval between adjacent beats and may be ambiguous between half-time and double-time; listen to confirm.",
    "Could not determine a fixed time signature and complete bar grid. Listen and set it manually; automatically detected downbeats are retained.",
    "The four-stem model does not separate Guitar / Piano independently; they may be mixed into Other.",
    "The six-stem Demucs model is experimental; Piano in particular may contain substantial bleed and artifacts.",
    "Current drum events use a spectral-rule baseline; instrument labels may be wrong, and confidence is a heuristic score.",
]
COMPAT_LEGACY_STAGES = [
    ("\u51c6\u5907\u5206\u6790", "Preparing analysis"),
    ("\u6392\u961f\u4e2d", "Queued"),
    ("\u5206\u6790\u5b8c\u6210", "Analysis complete"),
    ("\u5206\u6790\u5931\u8d25", "Analysis failed"),
    ("\u4efb\u52a1\u88ab\u4e2d\u65ad", "Task interrupted"),
]
COMPAT_LEGACY_JOB_ERROR = "\u670d\u52a1\u91cd\u542f\u4e2d\u65ad\u4e86\u5206\u6790\uff1b\u91cd\u65b0\u4e0a\u4f20\u76f8\u540c\u6587\u4ef6\u53ef\u91cd\u8bd5\u3002"


def test_legacy_metadata_projection_does_not_migrate_imported_files_or_sqlite(seeded):
    client = seeded["client"]
    folder = seeded["folder"]
    job_path = folder / "job.json"
    job = json.loads(job_path.read_text(encoding="utf-8"))
    job["filename"] = COMPAT_LEGACY_STAGES[2][0]
    job["error"] = COMPAT_LEGACY_JOB_ERROR
    for old_stage, english_stage in COMPAT_LEGACY_STAGES:
        job["stage"] = old_stage
        job_path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        assert client.get(f"/api/jobs/{JOB_ID}").json()["stage"] == english_stage
        assert client.get("/api/jobs").json()[0]["stage"] == english_stage
    job["stage"] = COMPAT_LEGACY_STAGES[2][0]
    job_path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")

    result_path = folder / "result.json"
    predictions_path = folder / "predictions.json"
    value = json.loads(result_path.read_text(encoding="utf-8"))
    value["filename"] = COMPAT_LEGACY_STAGES[2][0]
    value["warnings"] = list(COMPAT_LEGACY_WARNINGS)
    value["provenance"] = {"legacy_note": COMPAT_LEGACY_WARNINGS[1]}
    value["tracks"][0]["method"] = COMPAT_LEGACY_WARNINGS[2]
    value["events"][0].update(
        method=COMPAT_LEGACY_WARNINGS[3],
        source=COMPAT_LEGACY_WARNINGS[4],
        original={"timestamp": 1.0, "legacy_note": COMPAT_LEGACY_WARNINGS[5]},
    )
    encoded = json.dumps(value, ensure_ascii=False).encode()
    result_path.write_bytes(encoded)
    predictions_path.write_bytes(encoded)
    job_before = job_path.read_bytes()
    result_before = result_path.read_bytes()
    predictions_before = predictions_path.read_bytes()

    assert client.get(f"/api/jobs/{JOB_ID}").json()["error"] == (
        "Analysis was interrupted by a service restart. Upload the same file again to retry."
    )
    response = client.get(f"/api/jobs/{JOB_ID}/result")
    assert response.status_code == 200
    projected = response.json()
    assert projected["warnings"] == COMPAT_ENGLISH_WARNINGS
    assert projected["provenance"]["legacy_note"] == COMPAT_ENGLISH_WARNINGS[1]
    assert projected["tracks"][0]["method"] == COMPAT_ENGLISH_WARNINGS[2]
    assert projected["filename"] == COMPAT_LEGACY_STAGES[2][0]
    assert projected["events"][0]["method"] == COMPAT_LEGACY_WARNINGS[3]
    assert projected["events"][0]["source"] == COMPAT_LEGACY_WARNINGS[4]
    assert projected["events"][0]["original"]["legacy_note"] == COMPAT_LEGACY_WARNINGS[5]
    assert projected["revision"] == 0
    assert projected["grid"]["source"] == "unknown"

    with sqlite3.connect(seeded["data"] / ".musicscope-viewer.sqlite3") as db:
        row = db.execute(
            "SELECT base_json, revision, events_json, grid_json FROM results WHERE job_id=?",
            (JOB_ID,),
        ).fetchone()
        base_json_before = row[0]
    stored_base = json.loads(base_json_before)
    assert stored_base["warnings"] == COMPAT_LEGACY_WARNINGS
    assert stored_base["provenance"]["legacy_note"] == COMPAT_LEGACY_WARNINGS[1]
    assert result_path.read_bytes() == result_before
    assert predictions_path.read_bytes() == predictions_before
    assert job_path.read_bytes() == job_before

    exported = client.get(f"/api/jobs/{JOB_ID}/export?format=json")
    assert exported.status_code == 200
    assert exported.json()["warnings"] == COMPAT_ENGLISH_WARNINGS
    edited = client.patch(
        f"/api/jobs/{JOB_ID}/events/{EVENT_ID}",
        json={"revision": 0, "verified": True},
        headers=ORIGIN,
    )
    assert edited.status_code == 200
    edited_value = edited.json()
    assert edited_value["revision"] == 1
    assert edited_value["warnings"] == COMPAT_ENGLISH_WARNINGS
    edited_event = next(event for event in edited_value["events"] if event["id"] == EVENT_ID)
    assert edited_event["method"] == COMPAT_LEGACY_WARNINGS[3]
    assert edited_event["original"]["legacy_note"] == COMPAT_LEGACY_WARNINGS[5]
    with sqlite3.connect(seeded["data"] / ".musicscope-viewer.sqlite3") as db:
        after = db.execute(
            "SELECT base_json, revision, events_json, grid_json FROM results WHERE job_id=?",
            (JOB_ID,),
        ).fetchone()
    assert after[0] == base_json_before
    assert after[1] == 1
    edited_events = json.loads(after[2])
    stored_event = next(event for event in edited_events if event["id"] == EVENT_ID)
    assert stored_event["method"] == COMPAT_LEGACY_WARNINGS[3]
    assert stored_event["original"]["legacy_note"] == COMPAT_LEGACY_WARNINGS[5]
    assert json.loads(after[3]) == {
        "beats_per_bar": None,
        "first_downbeat_index": None,
        "source": "unknown",
    }
    assert result_path.read_bytes() == result_before
    assert predictions_path.read_bytes() == predictions_before
    assert job_path.read_bytes() == job_before

def _review_event(event_id, timestamp, instrument, confidence, source="model", original=None):
    kind = "kick" if instrument == "drums" else "activity"
    return {
        "id": event_id, "timestamp": timestamp, "duration": 0.1,
        "instrument": instrument, "event_type": kind,
        "beat_position": {"bar": None, "beat": None, "subdivision": 0.0},
        "confidence": confidence,
        "confidence_kind": "model" if confidence is not None else "none",
        "verified": False, "source": source, "original": original, "method": "test",
    }


def test_legacy_review_status_defaults_and_json_export(seeded):
    raw = json.loads((seeded["folder"] / "result.json").read_text(encoding="utf-8"))
    raw["events"][0].pop("review_status", None)
    raw["events"][0]["verified"] = True
    raw["events"][1].pop("review_status", None)
    raw["events"][1]["verified"] = False
    (seeded["folder"] / "result.json").write_text(json.dumps(raw), encoding="utf-8")

    result = seeded["client"].get(f"/api/jobs/{JOB_ID}/result").json()
    statuses = {event["id"]: event["review_status"] for event in result["events"]}
    assert statuses == {EVENT_ID: "accepted", SECOND_EVENT_ID: "unreviewed"}
    exported = seeded["client"].get(f"/api/jobs/{JOB_ID}/export?format=json").json()
    assert {event["id"]: event["review_status"] for event in exported["events"]} == statuses


def test_review_rejection_persists_and_exports_without_deleting(seeded):
    response = seeded["client"].post(
        f"/api/jobs/{JOB_ID}/review",
        json={"revision": 0, "decision": "reject", "event_ids": [EVENT_ID]},
        headers=ORIGIN,
    )
    assert response.status_code == 200
    result = response.json()
    rejected = next(event for event in result["events"] if event["id"] == EVENT_ID)
    assert result["revision"] == 1
    assert len(result["events"]) == 2
    assert rejected["review_status"] == "rejected"
    assert rejected["verified"] is False
    assert rejected["confidence"] == 0.91
    assert rejected["source"] == "human"
    assert rejected["original"]["confidence"] == 0.91
    assert rejected["original"]["source"] == "model"

    json_export = seeded["client"].get(f"/api/jobs/{JOB_ID}/export?format=json").json()
    json_rejected = next(event for event in json_export["events"] if event["id"] == EVENT_ID)
    assert json_rejected["review_status"] == "rejected"
    assert json_rejected["verified"] is False

    csv_response = seeded["client"].get(f"/api/jobs/{JOB_ID}/export?format=csv")
    rows = list(csv.DictReader(io.StringIO(csv_response.content.decode("utf-8-sig"))))
    csv_rejected = next(row for row in rows if row["id"] == EVENT_ID)
    assert csv_rejected["review_status"] == "rejected"
    assert csv_rejected["verified"] == "False"
    assert csv_rejected["confidence"] == "0.91"

    reopened = TestClient(create_app(seeded["data"], seeded["data"] / "no-frontend"))
    recovered = reopened.get(f"/api/jobs/{JOB_ID}/result").json()
    persisted = next(event for event in recovered["events"] if event["id"] == EVENT_ID)
    assert recovered["revision"] == 1
    assert persisted["review_status"] == "rejected"
    assert persisted["verified"] is False


def test_event_patch_review_decisions_keep_confidence_and_reject_conflicts(seeded):
    url = f"/api/jobs/{JOB_ID}/events/{EVENT_ID}"
    rejected = seeded["client"].patch(
        url,
        json={"revision": 0, "verified": False, "review_status": "rejected"},
        headers=ORIGIN,
    )
    assert rejected.status_code == 200
    event = next(item for item in rejected.json()["events"] if item["id"] == EVENT_ID)
    assert event["review_status"] == "rejected"
    assert event["verified"] is False
    assert event["confidence"] == 0.91
    assert event["source"] == "human"
    assert event["original"]["confidence"] == 0.91
    assert event["original"]["source"] == "model"

    accepted_false = seeded["client"].patch(
        url,
        json={"revision": 1, "verified": False, "review_status": "accepted"},
        headers=ORIGIN,
    )
    assert accepted_false.status_code == 422
    rejected_true = seeded["client"].patch(
        url,
        json={"revision": 1, "verified": True, "review_status": "rejected"},
        headers=ORIGIN,
    )
    assert rejected_true.status_code == 422
    assert seeded["client"].get(f"/api/jobs/{JOB_ID}/result").json()["revision"] == 1

    accepted = seeded["client"].patch(
        url,
        json={"revision": 1, "verified": True, "review_status": "accepted"},
        headers=ORIGIN,
    )
    assert accepted.status_code == 200
    event = next(item for item in accepted.json()["events"] if item["id"] == EVENT_ID)
    assert event["review_status"] == "accepted"
    assert event["verified"] is True
    assert event["confidence"] == 0.91


def test_threshold_review_uses_current_confidence_and_unreviewed_status(seeded):
    path = seeded["folder"] / "result.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["events"].extend([
        _review_event("3" * 32, 2.0, "guitar", 0.99),
        _review_event(
            "4" * 32, 2.25, "piano", None, source="human",
            original={"timestamp": 2.0, "confidence": 0.99},
        ),
        _review_event("5" * 32, 3.0, "drums", 0.92),
        _review_event("6" * 32, 3.5, "piano", 0.95),
    ])
    path.write_text(json.dumps(raw), encoding="utf-8")

    edited = seeded["client"].patch(
        f"/api/jobs/{JOB_ID}/events/{SECOND_EVENT_ID}",
        json={"revision": 0, "timestamp": 1.25},
        headers=ORIGIN,
    )
    assert edited.status_code == 200
    edited_event = next(event for event in edited.json()["events"] if event["id"] == SECOND_EVENT_ID)
    assert edited_event["confidence"] is None
    assert edited_event["original"]["confidence"] is None
    assert edited_event["review_status"] == "unreviewed"

    rejected = seeded["client"].post(
        f"/api/jobs/{JOB_ID}/review",
        json={"revision": 1, "decision": "reject", "event_ids": ["3" * 32]},
        headers=ORIGIN,
    )
    assert rejected.status_code == 200
    threshold = seeded["client"].post(
        f"/api/jobs/{JOB_ID}/review",
        json={
            "revision": 2, "decision": "accept", "minimum_confidence": 0.92,
            "instruments": ["drums"],
        },
        headers=ORIGIN,
    )
    assert threshold.status_code == 200
    result = threshold.json()
    assert result["revision"] == 3
    events = {event["id"]: event for event in result["events"]}
    assert events["5" * 32]["review_status"] == "accepted"
    assert events["5" * 32]["verified"] is True
    assert events["5" * 32]["confidence"] == 0.92
    assert events[EVENT_ID]["review_status"] == "unreviewed"
    assert events["6" * 32]["review_status"] == "unreviewed"
    assert events["3" * 32]["review_status"] == "rejected"
    assert events["4" * 32]["review_status"] == "unreviewed"
    assert events["4" * 32]["confidence"] is None
    assert events["4" * 32]["original"]["confidence"] == 0.99
    assert events[SECOND_EVENT_ID]["confidence"] is None
    assert events[SECOND_EVENT_ID]["original"]["confidence"] is None

    reset = seeded["client"].post(
        f"/api/jobs/{JOB_ID}/review",
        json={"revision": 3, "decision": "reset", "event_ids": ["5" * 32]},
        headers=ORIGIN,
    )
    assert reset.status_code == 200
    reset_event = next(event for event in reset.json()["events"] if event["id"] == "5" * 32)
    assert reset_event["review_status"] == "unreviewed"
    assert reset_event["verified"] is False
    assert reset_event["confidence"] == 0.92

    reaccepted = seeded["client"].post(
        f"/api/jobs/{JOB_ID}/review",
        json={
            "revision": 4, "decision": "accept", "minimum_confidence": 0.92,
            "instruments": ["drums"],
        },
        headers=ORIGIN,
    )
    assert reaccepted.status_code == 200
    final_event = next(event for event in reaccepted.json()["events"] if event["id"] == "5" * 32)
    assert reaccepted.json()["revision"] == 5
    assert final_event["review_status"] == "accepted"
    assert final_event["confidence"] == 0.92


def test_review_ids_validate_atomically_and_stale_requests_conflict(seeded):
    url = f"/api/jobs/{JOB_ID}/review"
    missing = seeded["client"].post(
        url,
        json={"revision": 0, "decision": "reject", "event_ids": [EVENT_ID, "9" * 32]},
        headers=ORIGIN,
    )
    assert missing.status_code == 404
    assert seeded["client"].get(f"/api/jobs/{JOB_ID}/result").json()["revision"] == 0

    malformed = seeded["client"].post(
        url, json={"revision": 0, "decision": "reject", "event_ids": ["not-an-id"]},
        headers=ORIGIN,
    )
    assert malformed.status_code == 422
    duplicate = seeded["client"].post(
        url, json={"revision": 0, "decision": "reject", "event_ids": [EVENT_ID, EVENT_ID]},
        headers=ORIGIN,
    )
    assert duplicate.status_code == 422

    accepted = seeded["client"].post(
        url, json={"revision": 0, "decision": "accept", "event_ids": [EVENT_ID]},
        headers=ORIGIN,
    )
    assert accepted.status_code == 200
    stale = seeded["client"].post(
        url, json={"revision": 0, "decision": "reject", "event_ids": [SECOND_EVENT_ID]},
        headers=ORIGIN,
    )
    assert stale.status_code == 409
    recovered = seeded["client"].get(f"/api/jobs/{JOB_ID}/result").json()
    assert recovered["revision"] == 1
    assert next(event for event in recovered["events"] if event["id"] == EVENT_ID)["review_status"] == "accepted"
    assert next(event for event in recovered["events"] if event["id"] == SECOND_EVENT_ID)["review_status"] == "unreviewed"


def test_review_endpoint_requires_json_and_enforces_body_limit(seeded):
    url = f"/api/jobs/{JOB_ID}/review"
    wrong_type = seeded["client"].post(
        url, content=b"{}", headers={**ORIGIN, "Content-Type": "text/plain"},
    )
    assert wrong_type.status_code == 415

    oversized = seeded["client"].post(
        url, content=b" " * 65537,
        headers={**ORIGIN, "Content-Type": "application/json"},
    )
    assert oversized.status_code == 413


def test_event_content_change_resets_review_unless_decided_in_same_patch(seeded):
    url = f"/api/jobs/{JOB_ID}/events/{EVENT_ID}"
    rejected = seeded["client"].patch(
        url, json={"revision": 0, "review_status": "rejected"}, headers=ORIGIN,
    )
    assert rejected.status_code == 200
    edited = seeded["client"].patch(
        url, json={"revision": 1, "timestamp": 1.25}, headers=ORIGIN,
    )
    assert edited.status_code == 200
    event = next(item for item in edited.json()["events"] if item["id"] == EVENT_ID)
    assert event["review_status"] == "unreviewed"
    assert event["verified"] is False
    assert event["confidence"] is None
    assert event["original"]["review_status"] == "unreviewed"
    assert event["original"]["confidence"] == 0.91

    explicitly_decided = seeded["client"].patch(
        url,
        json={"revision": 2, "timestamp": 1.5, "review_status": "accepted"},
        headers=ORIGIN,
    )
    assert explicitly_decided.status_code == 200
    event = next(item for item in explicitly_decided.json()["events"] if item["id"] == EVENT_ID)
    assert event["review_status"] == "accepted"
    assert event["verified"] is True
    assert event["confidence"] is None
