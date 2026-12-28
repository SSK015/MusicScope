import asyncio
import copy
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from . import store
from .config import DATA, DRUM_BACKENDS, FRONTEND, INSTRUMENTS, MAX_BYTES, SEPARATORS, VERSION
from .analysis import beat_position
from .legacy_metadata import normalized_review_status, present_job, present_result

executor = ThreadPoolExecutor(max_workers=1,thread_name_prefix='musicscope-analysis')


def run_job(job):
    try:
        store.update_job(job['id'],status='running',progress=.01,stage='Preparing analysis',error=None)
        from .pipeline import analyze
        result = analyze(job,store.directory(job['id']),lambda p,s:store.update_job(job['id'],progress=p,stage=s))
        for event in result.get('events',[]):
            event['review_status'] = normalized_review_status(event)
            event['verified'] = event['review_status'] == 'accepted'
        with store.LOCK:
            folder = store.directory(job['id'])
            store.atomic_write(folder/'predictions.json',result)
            store.atomic_write(folder/'result.json',result)
        store.update_job(job['id'],status='complete',progress=1,stage='Analysis complete')
    except Exception as exc:
        import traceback
        (store.directory(job['id'])/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
        store.update_job(job['id'],status='failed',stage='Analysis failed',error=f'{type(exc).__name__}: {exc}')


@asynccontextmanager
async def lifespan(app):
    # Restarted tasks cannot be assumed successful or left running indefinitely.
    for job in store.list_jobs():
        if job['status'] in ('queued','running'):
            store.update_job(job['id'],status='failed',stage='Task interrupted',error='Analysis was interrupted by a service restart. Upload the same file again to retry.')
    yield


app = FastAPI(title='MusicScope',version=VERSION,lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])


@app.middleware('http')
async def local_origin(request: Request, call_next):
    # Local tool: deny mutations initiated by arbitrary websites (including
    # multipart form POSTs which do not require browser CORS preflight).
    origin = request.headers.get('origin')
    if request.method in ('POST','PATCH','PUT','DELETE') and origin:
        from urllib.parse import urlparse
        parsed = urlparse(origin)
        if parsed.hostname not in ('127.0.0.1','localhost') or parsed.scheme != 'http' or parsed.port not in (8765,5173):
            return JSONResponse(status_code=403,content={'detail':'Only the local MusicScope interface can modify data.'})
    return await call_next(request)


@app.exception_handler(FileNotFoundError)
async def missing(request,exc):
    return JSONResponse(status_code=404,content={'detail':str(exc)})


@app.exception_handler(store.RevisionConflict)
async def conflict(request,exc):
    return JSONResponse(status_code=409,content={'detail':str(exc)})


@app.get('/api/health')
def health():
    import torch
    cuda = torch.cuda.is_available()
    return dict(status='ok',version=VERSION,device={'cuda':cuda,'name':torch.cuda.get_device_name(0) if cuda else None},
                capabilities={'separators':list(SEPARATORS),'drum_backends':list(DRUM_BACKENDS)})


@app.get('/api/jobs')
def jobs():
    return [present_job(job) for job in store.list_jobs()]


@app.post('/api/jobs',status_code=202)
async def upload(file: UploadFile = File(...), device: str = Form('auto'),
                 separator: str = Form('htdemucs'), drum_backend: str = Form('cnn')):
    if device not in ('auto','cpu','cuda') or separator not in SEPARATORS or drum_backend not in DRUM_BACKENDS:
        raise HTTPException(422,'Unsupported model or compute device.')
    filename = (file.filename or 'audio').replace('\\','/').split('/')[-1]
    if Path(filename).suffix.lower() not in ('.mp3','.wav','.flac'):
        raise HTTPException(422,'Upload an MP3, WAV, or FLAC audio file.')
    DATA.mkdir(parents=True,exist_ok=True)
    fd,tempname = tempfile.mkstemp(prefix='upload-',dir=DATA)
    digest = hashlib.sha256()
    size = 0
    try:
        with os.fdopen(fd,'wb') as out:
            while chunk := await file.read(1024*1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413,'Each file must be 200 MB or smaller.')
                digest.update(chunk)
                out.write(chunk)
        if not size:
            raise HTTPException(422,'The audio file is empty.')
        content_hash = digest.hexdigest()
        key = hashlib.sha256(f'{content_hash}|{separator}|{drum_backend}|{device}|{VERSION}'.encode()).hexdigest()[:32]
        folder = DATA/key
        with store.LOCK:
            if (folder/'job.json').exists():
                existing = store.read(folder/'job.json')
                if existing['status'] != 'failed':
                    return {**present_job(existing),'cached':True}
            pending = sum(j['status'] in ('queued','running') for j in store.list_jobs())
            if pending >= 3:
                raise HTTPException(429,'Three analysis jobs are already queued or running. Try again later.')
            folder.mkdir(exist_ok=True)
            shutil.move(tempname,folder/'input')
            job = dict(id=key,filename=filename,status='queued',progress=0,stage='Queued',error=None,
                       created_at=store.now(),separator=separator,device=device,drum_backend=drum_backend,input_sha256=content_hash)
            store.atomic_write(folder/'job.json',job)
            executor.submit(run_job,job)
        return job
    finally:
        Path(tempname).unlink(missing_ok=True)
        await file.close()


@app.get('/api/jobs/{job_id}')
def job_status(job_id: str):
    with store.LOCK:
        return present_job(store.read(store.directory(job_id)/'job.json'))


@app.get('/api/jobs/{job_id}/result')
def result(job_id: str):
    with store.LOCK:
        folder = store.directory(job_id)
        if store.read(folder/'job.json')['status'] != 'complete':
            raise HTTPException(409,'Analysis is not complete.')
        return present_result(store.read_result(folder))


@app.get('/api/jobs/{job_id}/audio/{stem}')
def audio(job_id: str, stem: str):
    if stem not in (*INSTRUMENTS,'original'):
        raise HTTPException(404,'Track not found.')
    path = store.directory(job_id)/f'{stem}.wav'
    if not path.exists():
        raise HTTPException(404,'Track is not available yet.')
    return FileResponse(path,media_type='audio/wav')


class Position(BaseModel):
    model_config = ConfigDict(extra='forbid')
    bar: int | None = Field(default=None,ge=1)
    beat: int | None = Field(default=None,ge=1,le=12)
    subdivision: float | None = Field(default=None,ge=0,lt=1,allow_inf_nan=False)


EVENT_TYPES = {'drums':{'kick','snare','hi_hat','closed_hi_hat','open_hi_hat','crash','ride','tom','unknown'},
               **{i:{'activity','onset','note','unknown'} for i in INSTRUMENTS if i!='drums'}}


class EventPatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: int = Field(ge=0)
    timestamp: float | None = Field(default=None,ge=0,allow_inf_nan=False)
    duration: float | None = Field(default=None,ge=0,allow_inf_nan=False)
    event_type: str | None = None
    beat_position: Position | None = None
    verified: bool | None = None
    review_status: Literal['unreviewed','accepted','rejected'] | None = None

    @model_validator(mode='after')
    def review_fields_agree(self):
        if self.verified is not None and self.review_status is not None:
            if self.verified != (self.review_status == 'accepted'):
                raise ValueError('review_status conflicts with verified.')
        return self


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: int = Field(ge=0)
    decision: Literal['accept','reject','reset']
    event_ids: list[str] | None = None
    minimum_confidence: float | None = Field(default=None,ge=0,le=1,allow_inf_nan=False)
    instruments: list[Literal['vocals','drums','bass','guitar','piano','other']] | None = None

    @model_validator(mode='before')
    @classmethod
    def reject_boolean_confidence(cls, value):
        if isinstance(value, dict) and isinstance(value.get('minimum_confidence'), bool):
            raise ValueError('minimum_confidence must be a number.')
        return value

    @model_validator(mode='after')
    def validate_selector(self):
        has_ids = self.event_ids is not None
        has_threshold = self.minimum_confidence is not None
        if has_ids == has_threshold:
            raise ValueError('Choose exactly one review selector.')
        if has_ids:
            if not self.event_ids or len(self.event_ids) > 2000:
                raise ValueError('event_ids must contain between 1 and 2000 event IDs.')
            if len(set(self.event_ids)) != len(self.event_ids):
                raise ValueError('event_ids must not contain duplicates.')
            if any(re.fullmatch(r'[a-f0-9]{32}', event_id) is None for event_id in self.event_ids):
                raise ValueError('Each event ID must be 32 lowercase hexadecimal characters.')
            if self.instruments is not None:
                raise ValueError('instruments can only be used with minimum_confidence.')
        elif self.decision != 'accept':
            raise ValueError('minimum_confidence can only be used to accept events.')
        return self


def validate_event(event, value):
    if event['event_type'] not in EVENT_TYPES[event['instrument']]:
        raise HTTPException(422,'This instrument does not support this event type.')
    if event['timestamp'] >= value['duration'] or event['timestamp']+event['duration'] > value['duration']+1e-6:
        raise HTTPException(422,'The event is outside the original audio duration.')
    pos = event.get('beat_position')
    meter = value['grid']['beats_per_bar']
    if pos and meter and pos.get('beat') and pos['beat'] > meter:
        raise HTTPException(422,'The beat number exceeds the number of beats per bar.')


@app.patch('/api/jobs/{job_id}/events/{event_id}')
def patch_event(job_id: str,event_id: str,patch: EventPatch):
    def change(value):
        event = next((e for e in value['events'] if e['id']==event_id),None)
        if event is None:
            raise HTTPException(404,'Event not found.')
        fields = patch.model_dump(exclude_unset=True,exclude={'revision'})
        for key,val in fields.items():
            if val is None and key != 'beat_position':
                raise HTTPException(422,f'{key} cannot be empty.')
        if not fields:
            raise HTTPException(422,'No fields to update.')
        original = event.get('original') or copy.deepcopy(event)
        if 'timestamp' in fields and 'beat_position' not in fields:
            fields['beat_position'] = beat_position(fields['timestamp'],value['beats'],value['grid'])
        content_fields = ('timestamp','duration','event_type','beat_position')
        content_changed = any(event.get(key)!=val for key,val in fields.items() if key in content_fields)
        explicit_decision = 'review_status' in fields or 'verified' in fields
        previous_status = normalized_review_status(event)
        if explicit_decision:
            target_status = fields.get('review_status')
            if target_status is None:
                target_status = 'accepted' if fields['verified'] else 'unreviewed'
        else:
            target_status = 'unreviewed' if content_changed else previous_status
        event.update({key:val for key,val in fields.items() if key not in ('verified','review_status')})
        event['review_status'] = target_status
        event['verified'] = target_status == 'accepted'
        event['original'] = original
        event['source'] = 'human'
        # Retain the model score in original; it is no longer confidence in edited content.
        if content_changed:
            event['confidence'] = None
            event['confidence_kind'] = 'none'
        validate_event(event,value)
        value['events'].sort(key=lambda e:(e['timestamp'],e['instrument'],e['event_type']))
    return present_result(store.mutate(job_id,patch.revision,'edit_event',change))


class EventCreate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: int = Field(ge=0)
    timestamp: float = Field(ge=0,allow_inf_nan=False)
    duration: float = Field(ge=0,allow_inf_nan=False)
    instrument: Literal['vocals','drums','bass','guitar','piano','other']
    event_type: str


@app.post('/api/jobs/{job_id}/events')
def create_event(job_id: str,new: EventCreate):
    def change(value):
        event = dict(id=uuid.uuid4().hex,**new.model_dump(exclude={'revision'}),confidence=None,confidence_kind='none',
                     verified=False,review_status='unreviewed',source='human',method='manual',original=None,
                     beat_position=beat_position(new.timestamp,value['beats'],value['grid']))
        validate_event(event,value)
        value['events'].append(event)
        value['events'].sort(key=lambda e:(e['timestamp'],e['instrument'],e['event_type']))
    return present_result(store.mutate(job_id,new.revision,'create_event',change))


@app.delete('/api/jobs/{job_id}/events/{event_id}')
def delete_event(job_id: str,event_id: str,revision: int):
    def change(value):
        events = [e for e in value['events'] if e['id']!=event_id]
        if len(events)==len(value['events']):
            raise HTTPException(404,'Event not found.')
        value['events'] = events
    return present_result(store.mutate(job_id,revision,'delete_event',change))


def _has_finite_confidence(event):
    score = event.get('confidence')
    if isinstance(score,bool) or not isinstance(score,(int,float)):
        return False
    try:
        return math.isfinite(score) and 0 <= score <= 1
    except (OverflowError,TypeError):
        return False


@app.post('/api/jobs/{job_id}/review')
def review_events(job_id: str,request: ReviewRequest):
    target_status = {'accept':'accepted','reject':'rejected','reset':'unreviewed'}[request.decision]

    def change(value):
        if request.event_ids is not None:
            by_id = {event['id']:event for event in value['events']}
            missing = [event_id for event_id in request.event_ids if event_id not in by_id]
            if missing:
                raise HTTPException(404,'Event not found.')
            selected = [by_id[event_id] for event_id in request.event_ids]
        else:
            selected = [
                event for event in value['events']
                if normalized_review_status(event) == 'unreviewed'
                and _has_finite_confidence(event)
                and event['confidence'] >= request.minimum_confidence
                and (request.instruments is None or event['instrument'] in request.instruments)
            ]
        for event in selected:
            original = event.get('original') or copy.deepcopy(event)
            event['review_status'] = target_status
            event['verified'] = target_status == 'accepted'
            event['original'] = original
            event['source'] = 'human'

    return present_result(store.mutate(job_id,request.revision,'review_events',change))


class GridPatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: int = Field(ge=0)
    beats_per_bar: Literal[3,4]
    first_downbeat_index: int = Field(ge=0)


@app.put('/api/jobs/{job_id}/grid')
def update_grid(job_id: str,patch: GridPatch):
    def change(value):
        if patch.first_downbeat_index>=len(value['beats']):
            raise HTTPException(422,'The first downbeat index is outside the beat list.')
        value['grid'] = patch.model_dump(exclude={'revision'}) | {'source':'human'}
        value['time_signature'] = f'{patch.beats_per_bar}/4'
        value.setdefault('original_downbeats',copy.deepcopy(value['downbeats']))
        value['downbeats'] = value['beats'][patch.first_downbeat_index::patch.beats_per_bar]
        for event in value['events']:
            original = event.get('original') or copy.deepcopy(event)
            pos = beat_position(event['timestamp'],value['beats'],value['grid'])
            if pos != event.get('beat_position'):
                event.update(original=original,beat_position=pos,verified=False,review_status='unreviewed',source='human')
    return present_result(store.mutate(job_id,patch.revision,'edit_grid',change))


@app.get('/api/jobs/{job_id}/export')
def export(job_id: str, format: Literal['json','csv']='json'):
    value = result(job_id)
    content = json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False) if format=='json' else store.export_csv(value)
    return Response(content.encode('utf-8-sig') if format=='csv' else content,
                    media_type='application/json' if format=='json' else 'text/csv; charset=utf-8',
                    headers={'Content-Disposition':f'attachment; filename="musicscope-{job_id}.{format}"'})


if FRONTEND.is_dir():
    app.mount('/',StaticFiles(directory=FRONTEND,html=True),name='frontend')
else:
    @app.get('/')
    def no_frontend():
        return {'message':'The frontend has not been built. Run scripts/setup.ps1, then restart the service.','api':'/docs'}
