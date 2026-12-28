"""Lightweight, inference-free MusicScope viewer."""
from __future__ import annotations
from collections.abc import Iterable
import copy, json, math, os, re, uuid
from bisect import bisect_right
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator
from .store import AUDIO_STEMS, InvalidImport, MissingResource, RevisionConflict, Store
from .legacy_metadata import present_job, present_result

LOCAL_ORIGINS = {
    "http://localhost", "http://localhost:8766", "http://localhost:5173",
    "http://127.0.0.1", "http://127.0.0.1:8766", "http://127.0.0.1:5173",
    "http://testserver",
}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "testserver"}
LOCAL_PORTS: dict[str, set[int | None]] = {
    "localhost": {None, 80, 8766, 5173},
    "127.0.0.1": {None, 80, 8766, 5173},
    "testserver": {None},
}


def _configured_origins(explicit: Iterable[str] | None = None) -> list[str]:
    if explicit is not None:
        raw_items = list(explicit)
    else:
        raw_items = []
        primary = os.environ.get("MUSICSCOPE_ORIGIN", "").strip()
        if primary:
            raw_items.append(primary)
        extra = os.environ.get("MUSICSCOPE_ALLOWED_ORIGINS", "")
        raw_items.extend(part.strip() for part in extra.split(",") if part.strip())
    return raw_items


def _build_allowlist(explicit: Iterable[str] | None = None):
    origins = set(LOCAL_ORIGINS)
    hosts = set(LOCAL_HOSTS)
    ports = {host: set(allowed) for host, allowed in LOCAL_PORTS.items()}
    for item in _configured_origins(explicit):
        origin = item.rstrip("/")
        try:
            parsed = urlsplit(origin)
        except ValueError:
            continue
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.path or parsed.query or parsed.fragment:
            continue
        host = parsed.hostname.lower()
        default_port = 443 if parsed.scheme == "https" else 80
        origins.add(origin)
        hosts.add(host)
        allowed_ports = ports.setdefault(host, set())
        if parsed.port is None or parsed.port == default_port:
            allowed_ports.update({None, default_port})
        else:
            allowed_ports.add(parsed.port)
    return origins, hosts, ports
EVENT_TYPES = {
    "drums": {"kick","snare","hi_hat","closed_hi_hat","open_hi_hat","crash","ride","tom","unknown"},
    **{name: {"activity","onset","note","unknown"}
       for name in ("vocals","bass","guitar","piano","other")},
}

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

class Position(StrictModel):
    bar: StrictInt | None = Field(default=None, ge=1)
    beat: StrictInt | None = Field(default=None, ge=1, le=12)
    subdivision: float | None = Field(default=None, ge=0, lt=1, allow_inf_nan=False)

class EventPatch(StrictModel):
    revision: StrictInt = Field(ge=0)
    timestamp: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    duration: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    event_type: str | None = None
    beat_position: Position | None = None
    verified: bool | None = None
    review_status: Literal["unreviewed", "accepted", "rejected"] | None = None

    @model_validator(mode="after")
    def consistent_review_decision(self):
        if (self.verified is not None and self.review_status is not None
            and self.verified != (self.review_status == "accepted")):
            raise ValueError("verified and review_status disagree.")
        return self

class EventCreate(StrictModel):
    revision: StrictInt = Field(ge=0)
    timestamp: float = Field(ge=0, allow_inf_nan=False)
    duration: float = Field(ge=0, allow_inf_nan=False)
    instrument: Literal["vocals","drums","bass","guitar","piano","other"]
    event_type: str

class ReviewRequest(StrictModel):
    revision: StrictInt = Field(ge=0)
    decision: Literal["accept", "reject", "reset"]
    event_ids: list[str] | None = None
    minimum_confidence: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    instruments: list[Literal["vocals", "drums", "bass", "guitar", "piano", "other"]] | None = None

    @field_validator("event_ids")
    @classmethod
    def valid_event_ids(cls, value):
        if value is None:
            return value
        if not 1 <= len(value) <= 2000:
            raise ValueError("event_ids must contain between 1 and 2000 ids.")
        if any(not isinstance(event_id, str)
               or not re.fullmatch(r"[0-9a-f]{32}", event_id) for event_id in value):
            raise ValueError("event_ids must be 32-character lowercase hex ids.")
        if len(set(value)) != len(value):
            raise ValueError("event_ids must not contain duplicates.")
        return value

    @field_validator("minimum_confidence", mode="before")
    @classmethod
    def confidence_is_not_boolean(cls, value):
        if isinstance(value, bool):
            raise ValueError("minimum_confidence must be a number.")
        return value

    @model_validator(mode="after")
    def valid_selector(self):
        if (self.event_ids is None) == (self.minimum_confidence is None):
            raise ValueError("Choose exactly one review selector.")
        if self.minimum_confidence is not None and self.decision != "accept":
            raise ValueError("minimum_confidence is valid only for accept.")
        if self.event_ids is not None and self.instruments is not None:
            raise ValueError("instruments can only filter a confidence threshold.")
        return self

class GridPatch(StrictModel):
    revision: StrictInt = Field(ge=0)
    beats_per_bar: Literal[3,4]
    first_downbeat_index: StrictInt = Field(ge=0)

def _host(value: str | None, hosts: set[str], ports: dict[str, set[int | None]]):
    if not value or value != value.strip() or any(char in value for char in "/?#@"):
        return None
    try:
        parsed = urlsplit("//" + value)
        host, port = parsed.hostname, parsed.port
    except ValueError:
        return None
    if parsed.netloc != value or not host:
        return None
    host = host.lower()
    if host not in hosts or port not in ports[host]:
        return None
    return host

def _origin_host(value: str | None, origins: set[str]):
    if value not in origins:
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    return parsed.hostname.lower() if parsed.hostname else None

def _beat_position(timestamp: float, beats: list[float], grid: dict):
    """Continuous beat fraction without timestamp snapping or invented meter."""
    if len(beats) < 2:
        return None
    index = bisect_right(beats, timestamp) - 1
    if index < 0:
        return None
    interval = (float(beats[index+1]) - float(beats[index])
                if index+1 < len(beats) else float(beats[-1])-float(beats[-2]))
    if interval <= 0:
        return None
    fraction = (timestamp-float(beats[index]))/interval
    if not 0 <= fraction < 1:
        return None
    subdivision = min(round(fraction, 5), .99999)
    meter, first = grid.get("beats_per_bar"), grid.get("first_downbeat_index")
    if meter is None or first is None or index < first:
        return {"bar": None, "beat": None, "subdivision": subdivision}
    return {"bar": (index-first)//meter+1, "beat": (index-first)%meter+1,
            "subdivision": subdivision}

def _sort_key(event):
    return event["timestamp"], event["instrument"], event["event_type"]

def _validate_event(event: dict, result: dict):
    instrument, kind = event.get("instrument"), event.get("event_type")
    if instrument not in EVENT_TYPES or kind not in EVENT_TYPES[instrument]:
        raise HTTPException(422, "This instrument does not support this event type.")
    duration, timestamp, length = result.get("duration"), event.get("timestamp"), event.get("duration")
    valid_numbers = all(
        not isinstance(v, bool) and isinstance(v, (int,float)) and math.isfinite(float(v))
        for v in (duration, timestamp, length)
    )
    if (not valid_numbers or duration <= 0 or timestamp < 0 or length < 0
        or timestamp >= duration or timestamp + length > duration + 1e-6):
        raise HTTPException(422, "The event is outside the original audio duration.")
    position = event.get("beat_position")
    meter = result.get("grid", {}).get("beats_per_bar")
    if position and meter and position.get("beat") and position["beat"] > meter:
        raise HTTPException(422, "The beat number exceeds the number of beats per bar.")

def create_app(
    data_dir: Path | str | None = None,
    frontend_dir: Path | str | None = None,
    allowed_origins: Iterable[str] | None = None,
):
    data = Path(data_dir or os.environ.get("MUSICSCOPE_DATA", "/var/lib/musicscope")).expanduser()
    frontend = Path(frontend_dir or os.environ.get(
        "MUSICSCOPE_FRONTEND", "/opt/musicscope/current/frontend/dist"
    )).expanduser()
    origins, hosts, ports = _build_allowlist(allowed_origins)
    app = FastAPI(title="MusicScope Viewer", version="viewer-1.0",
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store = Store(data)
    app.state.public_base = os.environ.get("MUSICSCOPE_PUBLIC_BASE", "/musicscope").rstrip("/") or "/"

    @app.middleware("http")
    async def security_boundary(request: Request, call_next):
        host = _host(request.headers.get("host"), hosts, ports)
        if host is None:
            return JSONResponse(status_code=400, content={"detail":"Invalid Host header"})
        # Reject disabled upload route before requiring a browser Origin.
        if request.method == "POST" and request.url.path == "/api/jobs":
            return JSONResponse(status_code=405, content={
                "detail":"This viewer does not accept uploads or run inference."
            }, headers={"Allow":"GET"})
        if request.method in {"POST","PATCH","PUT","DELETE"}:
            origin_host = _origin_host(request.headers.get("origin"), origins)
            if origin_host is None or origin_host != host:
                return JSONResponse(status_code=403, content={"detail":"Invalid Origin"})
            review_post = request.method == "POST" and request.url.path.endswith("/review")
            needs_json = request.method in {"PATCH","PUT"} or (
                request.method == "POST" and (
                    request.url.path.endswith("/events") or review_post
                )
            )
            if needs_json:
                content_type = request.headers.get("content-type","").split(";",1)[0].strip().lower()
                if content_type != "application/json":
                    return JSONResponse(status_code=415, content={"detail":"application/json required"})
                size = request.headers.get("content-length")
                if review_post and not size:
                    return JSONResponse(status_code=411, content={"detail":"Content-Length required"})
                if size:
                    try:
                        size_bytes = int(size)
                        if size_bytes < 0:
                            return JSONResponse(status_code=400, content={"detail":"Invalid Content-Length"})
                        if size_bytes > 65536:
                            return JSONResponse(status_code=413, content={"detail":"JSON body too large"})
                    except ValueError:
                        return JSONResponse(status_code=400, content={"detail":"Invalid Content-Length"})
        return await call_next(request)

    @app.exception_handler(MissingResource)
    async def missing(_request, _exc):
        return JSONResponse(status_code=404, content={"detail":"Analysis not found."})

    @app.exception_handler(InvalidImport)
    async def invalid_import(_request, _exc):
        return JSONResponse(status_code=409, content={"detail":"The imported analysis result cannot be read."})

    @app.exception_handler(RevisionConflict)
    async def revision_conflict(_request, _exc):
        return JSONResponse(status_code=409, content={"detail":"The result was updated. Reload it before editing."})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, _exc):
        return JSONResponse(status_code=422, content={"detail":"Invalid JSON body or request parameters"})

    @app.get("/api/health")
    def health():
        return {"status":"ok","mode":"viewer","inference_enabled":False,
                "device":{"cuda":False,"name":None},"capabilities":{"separators":[],"drum_backends":[]}}

    @app.get("/api/jobs")
    def jobs():
        return [present_job(job) for job in app.state.store.list_jobs()]

    @app.post("/api/jobs")
    def disabled_upload():
        raise HTTPException(405, "This viewer does not accept uploads or run inference.")

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        return present_job(app.state.store.get_job(job_id))

    def with_playback(result: dict, job_id: str) -> dict:
        result = present_result(result)
        # Playback is a response-only projection. Store methods and SQLite never
        # persist this field, so annotation revisions remain independent.
        playback = app.state.store.playback_manifest(job_id, result.get("duration"))
        if playback is None:
            return result
        result["playback"] = playback
        available_segments = set(playback["tracks"])
        for track in result.get("tracks", []):
            stem = track.get("instrument")
            if stem in available_segments:
                track["available"] = True
                track["audio_url"] = (
                    f"/api/jobs/{job_id}/audio/{stem}"
                    if app.state.store.has_full_audio(job_id, stem) else None
                )
        return result

    @app.get("/api/jobs/{job_id}/result")
    def get_result(job_id: str):
        return with_playback(app.state.store.result(job_id), job_id)

    def byte_range(header: str, size: int):
        if not header.startswith("bytes=") or "," in header or size <= 0:
            return None
        match = re.fullmatch(r"(\d*)-(\d*)", header[6:].strip())
        if not match:
            return None
        left, right = match.groups()
        if not left and not right:
            return None
        if not left:
            suffix = int(right)
            if suffix <= 0:
                return None
            start, end = max(0,size-suffix), size-1
        else:
            start, end = int(left), int(right) if right else size-1
        if start >= size or end < start:
            return None
        return start, min(end,size-1)

    def mp3_response(path: Path, request: Request):
        size = path.stat().st_size
        headers = {"Accept-Ranges":"bytes","Content-Type":"audio/mpeg"}
        raw_range = request.headers.get("range")
        if raw_range:
            selected = byte_range(raw_range, size)
            if selected is None:
                return Response(status_code=416, headers={**headers,"Content-Range":f"bytes */{size}"})
            start, end = selected
            length = end-start+1
            def ranged():
                with path.open("rb") as source:
                    source.seek(start)
                    remaining = length
                    while remaining:
                        part = source.read(min(65536,remaining))
                        if not part:
                            break
                        remaining -= len(part)
                        yield part
            headers.update({"Content-Range":f"bytes {start}-{end}/{size}",
                            "Content-Length":str(length)})
            return StreamingResponse(ranged(),status_code=206,media_type="audio/mpeg",headers=headers)
        def whole():
            with path.open("rb") as source:
                while part := source.read(65536):
                    yield part
        headers["Content-Length"] = str(size)
        return StreamingResponse(whole(),media_type="audio/mpeg",headers=headers)

    @app.get("/api/jobs/{job_id}/audio/{stem}")
    def audio(job_id: str, stem: str, request: Request):
        if stem not in AUDIO_STEMS:
            raise HTTPException(404, "Track not found.")
        return mp3_response(app.state.store.audio_path(job_id, stem), request)

    @app.get("/api/jobs/{job_id}/audio/{stem}/segments/{index}")
    def audio_segment(job_id: str, stem: str, index: int, request: Request):
        path = app.state.store.playback_segment_path(job_id, stem, index)
        return mp3_response(path, request)

    @app.patch("/api/jobs/{job_id}/events/{event_id}")
    def patch_event(job_id: str, event_id: str, patch: EventPatch):
        if not re.fullmatch(r"[0-9a-f]{32}",event_id):
            raise HTTPException(404,"Event not found.")
        def change(result):
            event = next((item for item in result["events"] if item.get("id")==event_id),None)
            if event is None:
                raise HTTPException(404,"Event not found.")
            fields = patch.model_dump(exclude_unset=True,exclude={"revision"})
            for key, value in fields.items():
                if value is None and key != "beat_position":
                    raise HTTPException(422,f"{key} cannot be empty.")
            if not fields:
                raise HTTPException(422,"No fields to update.")
            before = copy.deepcopy(event)
            explicit_decision = "verified" in fields or "review_status" in fields
            decision_status = None
            if "review_status" in fields:
                decision_status = fields["review_status"]
                if decision_status is None:
                    raise HTTPException(422,"review_status cannot be empty.")
            elif "verified" in fields:
                decision_status = "accepted" if fields["verified"] else "unreviewed"
            if "timestamp" in fields and "beat_position" not in fields:
                fields["beat_position"] = _beat_position(
                    fields["timestamp"],result["beats"],result["grid"])
            content_fields = {"timestamp", "duration", "event_type", "beat_position"}
            content_changed = any(
                event.get(key) != value for key, value in fields.items()
                if key in content_fields
            )
            event.update(fields)
            if explicit_decision:
                event["review_status"] = decision_status
                event["verified"] = decision_status == "accepted"
            elif content_changed:
                event["review_status"] = "unreviewed"
                event["verified"] = False
            if explicit_decision or content_changed:
                event["original"] = event.get("original") or before
                event["source"] = "human"
            if content_changed:
                event["confidence"] = None
                event["confidence_kind"] = "none"
            _validate_event(event,result)
            result["events"].sort(key=_sort_key)
            after = next(item for item in result["events"] if item["id"]==event_id)
            return {"event_id":event_id,"before":before,"after":copy.deepcopy(after)}
        return with_playback(
            app.state.store.mutate(job_id,patch.revision,"edit_event",change), job_id
        )

    @app.post("/api/jobs/{job_id}/events")
    def create_event(job_id: str, new: EventCreate):
        def change(result):
            event = {
                "id":uuid.uuid4().hex,"timestamp":new.timestamp,"duration":new.duration,
                "instrument":new.instrument,"event_type":new.event_type,
                "confidence":None,"confidence_kind":"none","verified":False,
                "review_status":"unreviewed",
                "source":"human","method":"manual","original":None,
                "beat_position":_beat_position(new.timestamp,result["beats"],result["grid"]),
            }
            _validate_event(event,result)
            result["events"].append(event)
            result["events"].sort(key=_sort_key)
            return {"event":copy.deepcopy(event)}
        return with_playback(
            app.state.store.mutate(job_id,new.revision,"create_event",change), job_id
        )

    @app.post("/api/jobs/{job_id}/review")
    def review_events(job_id: str, request_body: ReviewRequest):
        def change(result):
            by_id = {
                event.get("id"): event for event in result["events"]
                if isinstance(event, dict) and isinstance(event.get("id"), str)
            }
            if request_body.event_ids is not None:
                missing = [event_id for event_id in request_body.event_ids if event_id not in by_id]
                if missing:
                    raise HTTPException(404, "Event not found.")
                selected = [by_id[event_id] for event_id in request_body.event_ids]
            else:
                allowed_instruments = (
                    set(request_body.instruments) if request_body.instruments is not None else None
                )

                def current_confidence(event):
                    value = event.get("confidence")
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        return None
                    try:
                        score = float(value)
                    except (OverflowError, ValueError):
                        return None
                    return score if math.isfinite(score) and 0 <= score <= 1 else None

                selected = [
                    event for event in result["events"]
                    if isinstance(event, dict)
                    and event.get("review_status") == "unreviewed"
                    and (allowed_instruments is None
                         or event.get("instrument") in allowed_instruments)
                    and (score := current_confidence(event)) is not None
                    and score >= request_body.minimum_confidence
                ]

            status, verified = {
                "accept": ("accepted", True),
                "reject": ("rejected", False),
                "reset": ("unreviewed", False),
            }[request_body.decision]
            changes = []
            for event in selected:
                before = copy.deepcopy(event)
                event["original"] = event.get("original") or before
                event["source"] = "human"
                event["review_status"] = status
                event["verified"] = verified
                after = copy.deepcopy(event)
                if before != after:
                    changes.append({"event_id": event["id"], "before": before, "after": after})
            return {
                "decision": request_body.decision,
                "selected_count": len(selected),
                "changed_count": len(changes),
                "events": changes,
            }

        return with_playback(
            app.state.store.mutate(job_id, request_body.revision, "review_events", change), job_id
        )

    @app.delete("/api/jobs/{job_id}/events/{event_id}")
    def delete_event(job_id: str,event_id: str,revision: int=Query(ge=0)):
        if not re.fullmatch(r"[0-9a-f]{32}",event_id):
            raise HTTPException(404,"Event not found.")
        def change(result):
            index = next((i for i,event in enumerate(result["events"])
                          if event.get("id")==event_id),None)
            if index is None:
                raise HTTPException(404,"Event not found.")
            return {"event":copy.deepcopy(result["events"].pop(index))}
        return with_playback(
            app.state.store.mutate(job_id,revision,"delete_event",change), job_id
        )

    @app.put("/api/jobs/{job_id}/grid")
    def update_grid(job_id: str,patch: GridPatch):
        def change(result):
            if patch.first_downbeat_index >= len(result["beats"]):
                raise HTTPException(422,"The first downbeat index is outside the beat list.")
            before = {"grid":copy.deepcopy(result["grid"]),
                      "downbeats":copy.deepcopy(result["downbeats"]),
                      "time_signature":result.get("time_signature")}
            result["grid"] = {"beats_per_bar":patch.beats_per_bar,
                              "first_downbeat_index":patch.first_downbeat_index,
                              "source":"human"}
            result["time_signature"] = f"{patch.beats_per_bar}/4"
            result.setdefault("original_downbeats",copy.deepcopy(result["downbeats"]))
            result["downbeats"] = result["beats"][patch.first_downbeat_index::patch.beats_per_bar]
            count = 0
            for event in result["events"]:
                position = _beat_position(event["timestamp"],result["beats"],result["grid"])
                if position != event.get("beat_position"):
                    if not event.get("original"):
                        event["original"] = copy.deepcopy(event)
                    event["beat_position"] = position
                    event["review_status"] = "unreviewed"
                    event["verified"] = False
                    count += 1
            after = {"grid":result["grid"],"downbeats":result["downbeats"],
                     "time_signature":result["time_signature"]}
            return {"before":before,"after":after,"events_repositioned":count}
        return with_playback(
            app.state.store.mutate(job_id,patch.revision,"edit_grid",change), job_id
        )

    @app.get("/api/jobs/{job_id}/export")
    def export(job_id: str,format: Literal["json","csv"]="json"):
        value = present_result(app.state.store.result(job_id))
        if format == "json":
            body = json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)
            return Response(body,media_type="application/json",
                headers={"Content-Disposition":f'attachment; filename="musicscope-{job_id}.json"'})
        body = app.state.store.export_csv(value)
        return Response(body.encode("utf-8-sig"),media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition":f'attachment; filename="musicscope-{job_id}.csv"'})

    if frontend.is_dir():
        app.mount("/",StaticFiles(directory=str(frontend),html=True),name="frontend")
    else:
        @app.get("/")
        def root():
            return {"message":"MusicScope viewer frontend is not installed.","api":"/api/health"}
    return app

app = create_app()
