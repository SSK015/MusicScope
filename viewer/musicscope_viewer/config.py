"""Runtime paths for the lightweight MusicScope viewer."""
import os
from pathlib import Path
DATA=Path(os.environ.get("MUSICSCOPE_DATA","/var/lib/musicscope")).expanduser()
FRONTEND=Path(os.environ.get("MUSICSCOPE_FRONTEND","/opt/musicscope/current/frontend/dist")).expanduser()
PUBLIC_BASE=os.environ.get("MUSICSCOPE_PUBLIC_BASE","/musicscope")
