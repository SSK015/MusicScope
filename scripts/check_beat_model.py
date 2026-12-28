"""Compare an alternate pretrained beat model without changing a saved analysis."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
from musicscope.config import MODELS, THREADS
from musicscope.provenance import model_manifest
import numpy as np
import torch
from beat_this.inference import File2Beats


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('job_id')
    parser.add_argument('--checkpoint',choices=['small0','final0'],default='final0')
    args=parser.parse_args()
    if not re.fullmatch('[a-f0-9]{32}',args.job_id):
        raise ValueError('Invalid job ID')
    folder=ROOT/'data'/args.job_id
    torch.set_num_threads(THREADS)
    started=time.perf_counter()
    tracker=File2Beats(checkpoint_path=args.checkpoint,device='cuda',dbn=False)
    beats,downbeats=tracker(str(folder/'original.wav'))
    beats=np.asarray(beats)
    downbeats=np.asarray(downbeats)
    indices=[int(np.argmin(abs(beats-d))) for d in downbeats]
    intervals=np.diff(beats)
    record=dict(job_id=args.job_id,model=args.checkpoint,device='cuda',beats=beats.tolist(),downbeats=downbeats.tolist(),
                bpm=float(60/np.median(intervals)),downbeat_index_step_counts=dict(Counter(np.diff(indices).tolist())),
                elapsed_seconds=time.perf_counter()-started,ground_truth=False,
                checkpoint=model_manifest().get(f'torch/hub/checkpoints/beat_this-{args.checkpoint}.ckpt'),
                long_beat_intervals=[{'start':float(beats[i]),'end':float(beats[i+1]),'duration':float(v)} for i,v in enumerate(intervals) if v>1.5*np.median(intervals)])
    output=ROOT/'data'/'validation'/f'{args.job_id}-beat-{args.checkpoint}.json'
    output.write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k not in ('beats','downbeats','long_beat_intervals')} | {'beat_count':len(beats),'downbeat_count':len(downbeats),'long_beat_interval_count':len(record['long_beat_intervals'])}),flush=True)


if __name__=='__main__':
    main()
