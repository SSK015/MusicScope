import gc
import importlib.metadata
import time
import uuid
from pathlib import Path
import numpy as np
import soundfile as sf
from .config import INSTRUMENTS, MODELS, THREADS, VERSION
from .audio import decode, peaks
from .analysis import activity_intervals, beat_position, infer_grid, spectral_drums
from .provenance import model_manifest


def separate(y, sr, directory, model_name, requested_device, progress):
    import torch
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    torch.set_num_threads(THREADS)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if requested_device == 'auto' else requested_device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested, but PyTorch cannot use the GPU. Select CPU or install a CUDA-enabled build of PyTorch.')
    progress(.13,'Loading Demucs weights (downloaded on first use)')
    model = get_model(model_name).eval()
    audio = torch.from_numpy(y.T.copy())
    ref = audio.mean(0)
    mean, std = ref.mean(), ref.std().clamp_min(1e-8)
    audio = (audio - mean) / std
    outputs = {name: directory / f'{name}.wav' for name in model.sources}
    # Chunk the whole-song output on CPU; GPU only holds a <=5-second segment.
    progress(.2, f'Separating with Demucs · {device.upper()} · this stage may take several minutes')
    with torch.inference_mode():
        separated = apply_model(model,audio[None],device=device,shifts=0,split=True,
                                overlap=.25,segment=5,progress=False,num_workers=0)[0]
    separated = separated.cpu() * std + mean
    for name,data in zip(model.sources,separated):
        if data.shape[-1] != len(y):
            raise RuntimeError('The separator changed the audio length; analysis stopped to preserve the original timeline.')
        sf.write(outputs[name],data.T.numpy(),sr,subtype='FLOAT')
    del model, separated, audio
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outputs, device


def analyze(job, directory: Path, progress):
    started = time.perf_counter()
    progress(.03,'Decoding the original audio')
    y,sr = decode(directory/'input',directory/'original.wav')
    duration = len(y)/sr
    waveform = peaks(y)
    stems,device = separate(y,sr,directory,job['separator'],job['device'],progress)
    progress(.62,'Detecting beats and downbeats')
    from beat_this.inference import File2Beats
    tracker = File2Beats(checkpoint_path='small0',device=device,dbn=False)
    beats,downbeats = tracker(str(directory/'original.wav'))
    beats = sorted(set(float(v) for v in beats if 0 <= v < duration))
    downbeats = sorted(set(float(v) for v in downbeats if 0 <= v < duration))
    grid,signature = infer_grid(beats,downbeats)
    bpm = float(60/np.median(np.diff(beats))) if len(beats)>1 else None
    del tracker,y
    gc.collect()
    warnings = [
        'All automatic events are unverified predictions. Model scores are not probability-calibrated and must not be treated directly as ground truth.',
        'Vocal and melodic-instrument intervals are energy-based activity detections on separated stems and may include bleed; they are not lyrics, phrases, or note transcriptions.',
        'The drum model outputs only Kick / Snare / Hi-hat; open and closed hi-hats, Crash, Ride, and Toms are not yet classified automatically.',
        'Drum-event duration is the model activation duration, not the actual decay length of the drum hit.',
        'BPM is based on the median interval between adjacent beats and may be ambiguous between half-time and double-time; listen to confirm.',
    ]
    if signature:
        warnings.append(f'{signature} is a candidate inferred from the number of beats between downbeats; the denominator is interpreted as quarter notes, and the meter is unverified.')
    else:
        warnings.append('Could not determine a fixed time signature and complete bar grid. Listen and set it manually; automatically detected downbeats are retained.')
    if job['separator'] == 'htdemucs':
        warnings.append('The four-stem model does not separate Guitar / Piano independently; they may be mixed into Other.')
    else:
        warnings.append('The six-stem Demucs model is experimental; Piano in particular may contain substantial bleed and artifacts.')
    progress(.73,'Transcribing drums frame by frame')
    drums,drum_sr = sf.read(stems['drums'],dtype='float32',always_2d=True)
    if job['drum_backend'] == 'cnn':
        from .drums import transcribe_drums
        events = transcribe_drums(drums.mean(axis=1),drum_sr,MODELS)
    else:
        events = spectral_drums(drums.mean(axis=1),drum_sr)
        warnings.append('Current drum events use a spectral-rule baseline; instrument labels may be wrong, and confidence is a heuristic score.')
    del drums
    progress(.84,'Detecting activity intervals and computing the waveform')
    tracks = []
    for instrument in INSTRUMENTS:
        if instrument not in stems:
            tracks.append(dict(instrument=instrument,available=False,audio_url=None,method='not_separated',peaks=[]))
            continue
        audio,track_sr = sf.read(stems[instrument],dtype='float32',always_2d=True)
        tracks.append(dict(instrument=instrument,available=True,audio_url=f"/api/jobs/{job['id']}/audio/{instrument}",
                           method=job['separator'],peaks=peaks(audio)))
        if instrument != 'drums':
            for start,length in activity_intervals(audio.mean(axis=1),track_sr):
                events.append(dict(timestamp=start,duration=length,instrument=instrument,event_type='activity',
                                   confidence=None,confidence_kind='none',verified=False,source='heuristic',method='stem-energy-v1'))
        del audio
    for e in events:
        e.update(id=uuid.uuid4().hex,original=None,beat_position=beat_position(e['timestamp'],beats,grid))
        e['timestamp'] = round(float(e['timestamp']),6)
        e['duration'] = round(max(0,min(float(e['duration']),duration-e['timestamp'])),6)
    events = sorted(events,key=lambda e:(e['timestamp'],e['instrument'],e['event_type']))
    progress(.97,'Saving the analysis and raw predictions')
    packages = {name:importlib.metadata.version(name) for name in ['torch','torchaudio','demucs','librosa','beat-this','numpy']}
    return dict(schema_version=1,id=job['id'],filename=job['filename'],duration=duration,sample_rate=sr,revision=0,
                bpm=bpm,beats=beats,downbeats=downbeats,time_signature=signature,grid=grid,tracks=tracks,events=events,
                waveform=waveform,warnings=warnings,provenance=dict(engine=VERSION,device=device,separator=job['separator'],
                drum_backend=job['drum_backend'],beat_model='beat-this-small0',packages=packages,model_artifacts=model_manifest(),input_sha256=job['input_sha256'],
                elapsed_seconds=round(time.perf_counter()-started,3),time_reference='decoded original audio, seconds',
                separation=dict(segment_seconds=5,overlap=.25,shifts=0),verified_ground_truth=False))
