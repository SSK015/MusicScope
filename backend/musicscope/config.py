import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get('MUSICSCOPE_DATA', ROOT / 'data'))
MODELS = Path(os.environ.get('MUSICSCOPE_MODELS', ROOT / 'models'))
FRONTEND = ROOT / 'frontend' / 'dist'
VERSION = 'mvp-1.0.0'
MAX_BYTES = 200 * 1024 * 1024
MAX_SECONDS = 600
INSTRUMENTS = ('vocals', 'drums', 'bass', 'guitar', 'piano', 'other')
SEPARATORS = ('htdemucs', 'htdemucs_6s')
DRUM_BACKENDS = ('cnn', 'spectral')
THREADS = int(os.environ.get('MUSICSCOPE_THREADS', '2'))
os.environ.setdefault('TORCH_HOME', str(MODELS / 'torch'))
os.environ.setdefault('OMP_NUM_THREADS', str(THREADS))
os.environ.setdefault('MKL_NUM_THREADS', str(THREADS))
os.environ.setdefault('NUMBA_NUM_THREADS', str(THREADS))
