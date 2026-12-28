"""Verify and atomically import a local-compute playback bundle. Existing jobs are preserved."""
import argparse, hashlib, json, re, shutil, tarfile, tempfile, os, pwd
from pathlib import Path
ALLOWED={'job.json','result.json','bundle.json','original.mp3','vocals.mp3','drums.mp3','bass.mp3','guitar.mp3','piano.mp3','other.mp3'}

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while b:=f.read(1048576): h.update(b)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--owner',default=None)
    args=parser.parse_args()
    args.data.mkdir(parents=True,exist_ok=True)
    with tarfile.open(args.archive,'r:gz') as archive:
        members=archive.getmembers()
        ids={Path(m.name).parts[0] for m in members if Path(m.name).parts}
        if len(ids)!=1: raise ValueError('Expected exactly one job')
        job_id=ids.pop()
        if not re.fullmatch('[a-f0-9]{32}',job_id): raise ValueError('Invalid job ID')
        total=0
        for m in members:
            parts=Path(m.name).parts
            if m.isdir() and parts==(job_id,): continue
            if not m.isfile() or len(parts)!=2 or parts[0]!=job_id or parts[1] not in ALLOWED: raise ValueError('Unexpected archive path/type')
            total+=m.size
        if total>512*1024*1024: raise ValueError('Bundle too large')
        destination=args.data/job_id
        if destination.exists():
            print(json.dumps({'id':job_id,'status':'existing_preserved'}))
            return
        temporary=Path(tempfile.mkdtemp(prefix='.import-',dir=args.data))
        try:
            for m in members:
                if m.isfile():
                    path=temporary/Path(m.name).name
                    with archive.extractfile(m) as src,path.open('wb') as dst: shutil.copyfileobj(src,dst,1048576)
            manifest=json.loads((temporary/'bundle.json').read_text(encoding='utf-8'))
            if manifest['id']!=job_id: raise ValueError('Manifest ID mismatch')
            present={p.name for p in temporary.iterdir()}-{'bundle.json'}
            if present!=set(manifest['files']): raise ValueError('Manifest file list mismatch')
            for name,meta in manifest['files'].items():
                path=temporary/name
                if path.stat().st_size!=meta['bytes'] or digest(path)!=meta['sha256']: raise ValueError('Checksum failed: '+name)
            job=json.loads((temporary/'job.json').read_text(encoding='utf-8'))
            result=json.loads((temporary/'result.json').read_text(encoding='utf-8'))
            if job['id']!=job_id or job['status']!='complete' or result['id']!=job_id: raise ValueError('Incomplete job')
            if result['provenance']['input_sha256']!=manifest['input_sha256']: raise ValueError('Input hash mismatch')
            temporary.chmod(0o700)
            if args.owner:
                owner=pwd.getpwnam(args.owner)
                for item in [temporary,*temporary.iterdir()]:
                    os.chown(item,owner.pw_uid,owner.pw_gid)
                    item.chmod(0o700 if item.is_dir() else 0o600)
            temporary.rename(destination)
        finally:
            if temporary.exists(): shutil.rmtree(temporary)
    print(json.dumps({'id':job_id,'status':'imported','bytes':total}))

if __name__=='__main__': main()
