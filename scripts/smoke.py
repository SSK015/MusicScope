"""Real model/API smoke test. Synthetic audio is never a song accuracy benchmark."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from musicscope.app import app


def synthetic(path):
    sr=44100
    y=np.zeros(sr*12,dtype=np.float32)
    rng=np.random.default_rng(42)
    for i,t in enumerate(np.arange(.5,11.5,.25)):
        x=np.arange(int(.1*sr))/sr
        hat=.06*rng.normal(size=len(x))*np.exp(-x*90)
        y[int(t*sr):int(t*sr)+len(x)]+=hat
        if i%4==0:
            x=np.arange(int(.25*sr))/sr
            kick=.4*np.sin(2*np.pi*(60*x+10*x*np.exp(-x*25)))*np.exp(-x*22)
            y[int(t*sr):int(t*sr)+len(x)]+=kick
        if i%4==2:
            x=np.arange(int(.15*sr))/sr
            snare=.12*rng.normal(size=len(x))*np.exp(-x*27)
            y[int(t*sr):int(t*sr)+len(x)]+=snare
    t=np.arange(len(y))/sr
    y+=.06*np.sin(2*np.pi*110*t)*(np.sin(2*np.pi*t)>0)
    y[2*sr:4*sr]+=(.08*np.sin(2*np.pi*330*t[2*sr:4*sr])).astype(np.float32)
    sf.write(path,np.column_stack([y,y]),sr,subtype='PCM_16')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--audio',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    parser.add_argument('--separator',choices=['htdemucs','htdemucs_6s'],default='htdemucs')
    args=parser.parse_args()
    folder=ROOT/'data'/'validation'
    folder.mkdir(parents=True,exist_ok=True)
    path=args.audio
    if path is None:
        path=folder/'SYNTHETIC_pipeline_smoke_12s.wav'
        if not path.exists():
            synthetic(path)
    with TestClient(app) as client:
        print(json.dumps(client.get('/api/health').json()),flush=True)
        with path.open('rb') as f:
            upload=client.post('/api/jobs',files={'file':(path.name,f,'audio/wav')},
                               data={'device':args.device,'separator':args.separator,'drum_backend':'cnn'})
        upload.raise_for_status()
        job=upload.json()
        print(json.dumps(job,ensure_ascii=False),flush=True)
        last=''
        deadline=time.monotonic()+1800
        while job['status'] not in ('complete','failed'):
            if time.monotonic()>deadline:
                raise TimeoutError('Analysis exceeded 30-minute smoke timeout')
            time.sleep(1)
            job=client.get(f"/api/jobs/{job['id']}").json()
            if job['stage']!=last:
                print(job['stage'],flush=True)
                last=job['stage']
        if job['status']=='failed':
            raise RuntimeError(job['error'])
        result=client.get(f"/api/jobs/{job['id']}/result").json()
        available=[t for t in result['tracks'] if t['available']]
        for track in available:
            info=sf.info(ROOT/'data'/job['id']/f"{track['instrument']}.wav")
            assert abs(info.duration-result['duration'])<1/result['sample_rate']
        for event in result['events']:
            assert 0<=event['timestamp']<result['duration']
            assert 0<=event['duration']<=result['duration']-event['timestamp']+1e-5
            assert event['verified'] is False
        for fmt in ('json','csv'):
            response=client.get(f"/api/jobs/{job['id']}/export?format={fmt}")
            response.raise_for_status()
            (folder/f"{job['id']}.{fmt}").write_bytes(response.content)
        summary=dict(job_id=job['id'],input=str(path),synthetic=args.audio is None,device=args.device,separator=args.separator,
                     duration=result['duration'],bpm=result['bpm'],time_signature=result['time_signature'],
                     beats=len(result['beats']),events=len(result['events']),available_tracks=len(available),
                     elapsed_seconds=result['provenance']['elapsed_seconds'],packages=result['provenance']['packages'],
                     checks=['all stem lengths match original','events inside original time range','JSON and CSV HTTP 200','automatic events unverified'],
                     accuracy_validated=False)
        (folder/f"{job['id']}-summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
        print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
