"""Independent librosa tempo check; never edits model predictions or bar grids."""
import argparse
import json
from pathlib import Path
import re
import time
import librosa
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('job_id')
    args=parser.parse_args()
    if not re.fullmatch('[a-f0-9]{32}',args.job_id):
        raise ValueError('Invalid job ID')
    root=Path(__file__).resolve().parents[1]
    folder=root/'data'/args.job_id
    result=json.loads((folder/'predictions.json').read_text(encoding='utf-8'))
    started=time.perf_counter()
    y,sr=librosa.load(folder/'original.wav',sr=22050,mono=True)
    onset=librosa.onset.onset_strength(y=y,sr=sr,hop_length=512)
    tempo,frames=librosa.beat.beat_track(onset_envelope=onset,sr=sr,hop_length=512)
    bpm=float(np.asarray(tempo).reshape(-1)[0])
    record=dict(job_id=args.job_id,duration=len(y)/sr,method='librosa.beat.beat_track default tempo prior',
                version=librosa.__version__,sample_rate=sr,hop_length=512,librosa_bpm=bpm,
                librosa_beats=len(frames),primary_bpm=result['bpm'],
                relative_bpm_difference=abs(bpm-result['bpm'])/result['bpm'] if result['bpm'] else None,
                elapsed_seconds=time.perf_counter()-started,ground_truth=False,
                caveat='Agreement between algorithms is a sanity check, not manually verified tempo or meter.')
    destination=root/'data'/'validation'/f'{args.job_id}-rhythm-check.json'
    destination.write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)


if __name__=='__main__':
    main()
