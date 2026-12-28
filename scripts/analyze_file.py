"""Submit a complete recording to the already-running local MusicScope server."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import httpx

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('audio',type=Path)
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='cuda')
    parser.add_argument('--separator',choices=['htdemucs','htdemucs_6s'],default='htdemucs')
    args=parser.parse_args()
    source=args.audio.resolve(strict=True)
    with httpx.Client(base_url='http://127.0.0.1:8765',timeout=120) as client:
        with source.open('rb') as audio:
            response=client.post('/api/jobs',files={'file':(source.name,audio,'application/octet-stream')},
                                 data={'device':args.device,'separator':args.separator,'drum_backend':'cnn'})
        response.raise_for_status()
        job=response.json()
        print(json.dumps(job,ensure_ascii=False),flush=True)
        stage=None
        deadline=time.monotonic()+3600
        while job['status'] not in ('complete','failed'):
            if time.monotonic()>deadline:
                raise TimeoutError('Client polling timed out; the server task continues and can be inspected in the UI')
            time.sleep(2)
            response=client.get(f"/api/jobs/{job['id']}")
            response.raise_for_status()
            job=response.json()
            if stage!=job['stage']:
                print(json.dumps({k:job[k] for k in ('status','progress','stage','error')},ensure_ascii=False),flush=True)
                stage=job['stage']
        if job['status']=='failed':
            raise RuntimeError(job['error'])
        response=client.get(f"/api/jobs/{job['id']}/result")
        response.raise_for_status()
        result=response.json()
        output=ROOT/'data'/'validation'
        output.mkdir(exist_ok=True,parents=True)
        for fmt in ('json','csv'):
            response=client.get(f"/api/jobs/{job['id']}/export",params={'format':fmt})
            response.raise_for_status()
            (output/f"{job['id']}.{fmt}").write_bytes(response.content)
        counts=Counter(f"{e['instrument']}/{e['event_type']}" for e in result['events'])
        summary=dict(job_id=job['id'],filename=result['filename'],duration=result['duration'],bpm=result['bpm'],
                     time_signature=result['time_signature'],grid=result['grid'],beats=len(result['beats']),
                     downbeats=len(result['downbeats']),events=counts,provenance=result['provenance'],warnings=result['warnings'],
                     accuracy_validated=False)
        (output/f"{job['id']}-summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
