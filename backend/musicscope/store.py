import copy
import csv
import io
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from .config import DATA
from .legacy_metadata import normalized_review_status

LOCK = threading.RLock()


def now():
    return datetime.now(timezone.utc).isoformat()


def directory(job_id):
    if not re.fullmatch(r'[a-f0-9]{32}', job_id):
        raise FileNotFoundError('Analysis not found.')
    path = DATA / job_id
    if not (path/'job.json').is_file():
        raise FileNotFoundError('Analysis not found.')
    return path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_result(folder):
    """Recover an interrupted edit before exposing a revision to any client."""
    path = Path(folder)/'result.json'
    value = read(path)
    pending = Path(folder)/'pending-edit.json'
    if pending.exists():
        audit = read(pending)
        if audit['revision'] == value['revision']+1:
            value = audit['after']
            atomic_write(path,value)
        if audit['revision'] == value['revision']:
            history = Path(folder)/'history'
            history.mkdir(exist_ok=True)
            atomic_write(history/f"{audit['revision']:06d}.json",audit)
            pending.unlink()
        else:
            raise RuntimeError('Edit-log revision mismatch. Preserve the data directory and inspect pending-edit.json.')
    return value


def atomic_write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def list_jobs():
    DATA.mkdir(parents=True,exist_ok=True)
    jobs = []
    with LOCK:
        for file in DATA.glob('*/job.json'):
            try:
                jobs.append(read(file))
            except (ValueError,OSError):
                continue
    return sorted(jobs,key=lambda j:j['created_at'],reverse=True)


def update_job(job_id, **changes):
    with LOCK:
        path = directory(job_id)/'job.json'
        value = read(path)
        value.update(changes)
        atomic_write(path,value)
        return value


def mutate(job_id, revision, action, change):
    with LOCK:
        folder = directory(job_id)
        path = folder/'result.json'
        if not path.exists():
            raise FileNotFoundError('Analysis is not complete.')
        value = read_result(folder)
        if value['revision'] != revision:
            raise RevisionConflict('The result was updated. Reload it before editing.')
        before = copy.deepcopy(value)
        change(value)
        value['revision'] += 1
        audit = {'timestamp':now(),'action':action,'revision':value['revision'],'before':before,'after':value}
        # Write-ahead journal makes any interruption recoverable on next read.
        history = folder/'history'
        history.mkdir(exist_ok=True)
        atomic_write(folder/'pending-edit.json',audit)
        atomic_write(path,value)
        atomic_write(history/f"{value['revision']:06d}.json",audit)
        (folder/'pending-edit.json').unlink()
        return value


class RevisionConflict(Exception):
    pass


def export_csv(result):
    out = io.StringIO(newline='')
    fields = ['id','timestamp','duration','instrument','event_type','bar','beat','subdivision','confidence',
              'confidence_kind','verified','review_status','source','method','original_timestamp','original_json']
    writer = csv.DictWriter(out,fieldnames=fields)
    writer.writeheader()
    for event in result['events']:
        row = {key:event.get(key) for key in fields if key in event}
        row['review_status'] = normalized_review_status(event)
        row['verified'] = row['review_status'] == 'accepted'
        row.update({key:(event.get('beat_position') or {}).get(key) for key in ('bar','beat','subdivision')})
        original = event.get('original')
        row['original_timestamp'] = original.get('timestamp') if original else event['timestamp']
        row['original_json'] = json.dumps(original,ensure_ascii=False) if original else ''
        writer.writerow(row)
    return out.getvalue()
