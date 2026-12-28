"""Signal analysis with explicit uncertainty and no song-specific constants."""
import math
from collections import Counter
import numpy as np
from scipy.signal import find_peaks


def infer_grid(beats, downbeats):
    unknown = {'beats_per_bar': None, 'first_downbeat_index': None, 'source': 'unknown'}
    if len(beats) < 5 or len(downbeats) < 4:
        return unknown, None
    b = np.asarray(beats)
    indices = np.array([int(np.argmin(abs(b-d))) for d in downbeats])
    if any(abs(b[i]-d) > .08 for i,d in zip(indices,downbeats)):
        return unknown, None
    counts = np.diff(indices)
    meter, count = Counter(counts.tolist()).most_common(1)[0]
    # Only assign a constant bar grid if all detected bar intervals agree.
    # A missed downbeat or changing meter should not silently shift later bars.
    if meter not in (3,4) or count != len(counts):
        return unknown, None
    return {'beats_per_bar': int(meter), 'first_downbeat_index': int(indices[0]), 'source': 'model'}, f'{meter}/4'


def beat_position(timestamp, beats, grid):
    """Continuous beat fraction; never move or snap the original timestamp."""
    if len(beats) < 2:
        return None
    b = np.asarray(beats)
    i = int(np.searchsorted(b, timestamp, side='right') - 1)
    if i < 0:
        return None
    interval = float(b[i+1] - b[i]) if i+1 < len(b) else float(b[-1]-b[-2])
    if interval <= 0:
        return None
    fraction = (timestamp-float(b[i]))/interval
    if not 0 <= fraction < 1:
        return None
    subdivision = min(round(fraction,5),.99999)
    meter, first = grid.get('beats_per_bar'), grid.get('first_downbeat_index')
    if meter is None or first is None or i < first:
        return {'bar': None, 'beat': None, 'subdivision': subdivision}
    return {'bar': (i-first)//meter+1, 'beat': (i-first)%meter+1, 'subdivision': subdivision}


def activity_intervals(y, sr, *, min_duration=.12, merge_gap=.18):
    """Energy-based stem activity, NOT speech recognition or note transcription.

    Windows are left-aligned (no hidden center offset); intervals are clipped
    to original duration. No probability is invented for this threshold detector.
    """
    y = np.asarray(y, dtype=np.float32)
    hop = max(1, round(.01*sr))
    n = math.ceil(len(y)/hop)
    if n == 0:
        return []
    padded = np.pad(y, (0, n*hop-len(y)))
    rms = np.sqrt(np.mean(padded.reshape(n,hop)**2, axis=1))
    if rms.max() < 1e-4:
        return []
    threshold = max(1e-4, float(np.percentile(rms,95)) * .035)
    mask = rms > threshold
    edges = np.diff(np.r_[False,mask,False].astype(int))
    runs = list(zip(np.where(edges==1)[0]*hop/sr, np.where(edges==-1)[0]*hop/sr))
    merged = []
    for start,end in runs:
        if merged and start-merged[-1][1] <= merge_gap:
            merged[-1][1] = end
        else:
            merged.append([float(start),float(end)])
    duration = len(y)/sr
    return [(s,min(e,duration)-s) for s,e in merged if min(e,duration)-s >= min_duration]


def spectral_drums(y, sr):
    """Explicit opt-in baseline. Band flux yields independent coarse candidates.

    Overlapping bands and cymbal leakage cause false positives. Scores are
    uncalibrated heuristic prominence, never presented as model probabilities.
    """
    import librosa
    if not len(y) or np.max(np.abs(y)) < 1e-5:
        return []
    target_sr = 22050
    if sr != target_sr:
        y = librosa.resample(y,orig_sr=sr,target_sr=target_sr)
    hop = 220
    power = abs(librosa.stft(y,n_fft=1024,hop_length=hop))**2
    freqs = librosa.fft_frequencies(sr=target_sr,n_fft=1024)
    events = []
    for label,lo,hi in [('kick',35,160),('snare',180,2500),('hi_hat',6000,10500)]:
        energy = np.log1p(power[(freqs>=lo)&(freqs<=hi)].sum(axis=0))
        flux = np.maximum(np.diff(energy,prepend=energy[0]),0)
        if flux.max() < 1e-5:
            continue
        threshold = max(float(np.median(flux)+1.5*np.std(flux)),.08*float(flux.max()))
        frames,props = find_peaks(flux,height=threshold,distance=max(1,int(.065*target_sr/hop)),prominence=threshold*.5)
        for frame,score in zip(frames,props['peak_heights']):
            timestamp = float(frame*hop/target_sr)
            if timestamp < len(y)/target_sr:
                events.append(dict(timestamp=timestamp,duration=.05,instrument='drums',event_type=label,
                                   confidence=float(min(1,score/max(flux.max(),1e-8))), confidence_kind='heuristic',
                                   verified=False,source='heuristic',method='spectral-band-flux-v1'))
    return sorted(events,key=lambda e:e['timestamp'])
