"""Package the exact Linux-built viewer, with source offer and no user data/secrets."""
import datetime, hashlib, json, tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def filt(info):
    if '__pycache__' in info.name or info.name.endswith('.pyc'): return None
    return info
def main():
    assert (ROOT/'frontend/dist/index.html').is_file()
    source_paths=['README.md', 'README_zh.md', 'THIRD_PARTY.md', 'CONTRACT.md', 'CONTRIBUTING.md', 'SECURITY.md', 'CODE_OF_CONDUCT.md', 'CHANGELOG.md', 'requirements.txt', 'requirements-stage.txt', 'requirements.lock.txt', 'pytest.ini', '.gitignore', '.gitattributes', 'backend', 'tests', 'docs', 'frontend/src', 'frontend/tests', 'frontend/index.html', 'frontend/vite.config.ts', 'frontend/tsconfig.json', 'frontend/package.json', 'frontend/package-lock.json', 'viewer/musicscope_viewer', 'viewer/requirements.txt', 'viewer/requirements.lock', 'viewer/requirements-dev.txt', 'viewer/tests', 'viewer/README.md', 'deploy', 'scripts', 'LICENSE']
    with tarfile.open(ROOT/'frontend/dist/source.tar.gz','w:gz') as archive:
        for name in source_paths: archive.add(ROOT/name,arcname=name,filter=filt)
    version=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=ROOT/'artifacts'
    out.mkdir(exist_ok=True)
    target=out/('musicscope-'+version+'.tar.gz')
    with tarfile.open(target,'w:gz') as archive:
        for name in ['frontend/dist','viewer/musicscope_viewer','viewer/requirements.txt','viewer/requirements.lock','viewer/README.md','deploy','LICENSE']:
            archive.add(ROOT/name,arcname=name,filter=filt)
    record={'version':version,'archive':str(target),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    (out/'latest.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record),flush=True)
if __name__=='__main__': main()
