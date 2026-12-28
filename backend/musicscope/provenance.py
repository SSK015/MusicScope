import hashlib
import json
from pathlib import Path
from .config import MODELS
from .store import atomic_write


def model_manifest():
    """Hash only new/changed artifacts; reuse size/mtime verification records."""
    path = MODELS/'manifest.json'
    previous = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    records = {}
    for artifact in sorted(MODELS.rglob('*')):
        if artifact.suffix not in ('.th','.ckpt','.onnx'):
            continue
        stat=artifact.stat()
        name=artifact.relative_to(MODELS).as_posix()
        record=previous.get(name,{})
        if record.get('size')!=stat.st_size or record.get('mtime_ns')!=stat.st_mtime_ns:
            digest=hashlib.sha256()
            with artifact.open('rb') as source:
                while chunk:=source.read(1024*1024):
                    digest.update(chunk)
            record=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns,sha256=digest.hexdigest())
        records[name]=record
    atomic_write(path,records)
    return records
