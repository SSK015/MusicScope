# MusicScope Hosted Review Viewer

This directory contains a lightweight FastAPI service for reviewing completed MusicScope analyses. It has no machine-learning dependencies, does not accept uploads, and does not run inference.

## Runtime

The production runtime uses Python 3.10 and the exact package set in requirements.lock. Configure paths with environment variables:

- MUSICSCOPE_DATA: imported job folders and the viewer SQLite database. The deployment uses /var/lib/musicscope.
- MUSICSCOPE_FRONTEND: built frontend assets. The deployment uses /opt/musicscope/current/frontend/dist.
- MUSICSCOPE_PUBLIC_BASE: public reverse-proxy prefix, such as /musicscope.

Run the service from the selected release directory and bind it to loopback:

~~~sh
export MUSICSCOPE_DATA=/var/lib/musicscope
export MUSICSCOPE_FRONTEND=/opt/musicscope/current/frontend/dist
export MUSICSCOPE_PUBLIC_BASE=/musicscope
cd /opt/musicscope/current
/opt/musicscope/.venv/bin/python -m uvicorn musicscope_viewer.app:app \
  --app-dir /opt/musicscope/current/viewer --host 127.0.0.1 --port 8766
~~~

Nginx owns HTTPS and HTTP Basic Authentication and must protect every public path under the viewer prefix, including static files, APIs, audio, exports, and any source offer. This backend intentionally has no password configuration. Keep the service on loopback behind the authenticated reverse proxy.

The browser-facing API stays under /api/...; the frontend prefixes those paths with MUSICSCOPE_PUBLIC_BASE. Audio responses use audio/mpeg, support single byte ranges, and are served only from fixed, validated job paths.

## Imported data and edits

A job folder is named by a lowercase 32-character hexadecimal ID. It contains job.json, result.json, predictions.json when present, an original MP3, and available stem MP3s. Segmented exports may also contain playback.json and four-second MP3 segments for synchronized playback.

Imports are read-only. On first result access, the viewer copies the imported result into SQLite state. Later imports use INSERT OR IGNORE, so an existing edited result is not replaced by source JSON. SQLite stores the imported base result once, mutable event and grid fields, and compact per-edit audit deltas in transactions. A restart retains committed edits and rolls back an interrupted transaction without storing a full waveform snapshot for each edit.

Only fixed audio filenames are served. Job IDs, folder symlinks, and audio-file symlinks are checked before access. API responses use a fixed job schema and do not expose filesystem paths.

For mutating requests, the viewer requires an exact match against its configured Origin allowlist and an allowed Host and port; the Origin host must also match the Host header. These deployment-specific constants (PUBLIC_ORIGIN, ORIGINS, HOSTS, and PORTS) are in viewer/musicscope_viewer/app.py. Update them together when you change the public hostname or local development origins. MUSICSCOPE_PUBLIC_BASE configures the URL prefix separately; it does not change the host allowlist. Origin checks are a CSRF boundary, not user authentication. Nginx Basic Authentication protects public access. The upload endpoint is disabled and returns 405.

## Playback and event review

Segmented playback serves authenticated audio under /api/jobs/<id>/audio/<stem>/segments/<index>, through the configured reverse-proxy prefix. Each playable interval is four seconds, with MP3 encoder context guards. The browser shares one audio clock across tracks. If a segment is missing, the playhead holds at the last complete boundary until all tracks can resume together. Pause, seek, and playback-mode changes retain the current song's segment cache; changing songs clears it. Decoded audio cache targets 64 MiB plus scheduled or in-flight buffers.

Kick, Snare, and Hi-hat annotations appear on separate rows over the same drum stem; these lanes do not represent isolated drum-piece audio. The beat ruler shows beat numbers and eighth-note ampersands when zoomed in. If meter is unknown, the viewer labels its 1 & 2 & 3 & 4 & display as an unconfirmed 4/4 reference count anchored at the first predicted downbeat. It does not save 4/4, alter bar mapping, or verify events.

Clicking an event selects and auditions its associated stem. Drum events play from 80 ms before the timestamp to 650 ms after it; other activity previews are capped at three seconds. If the instrument was not separated, the viewer plays a labeled preview from the original mix. Preview clips share the audio cache and clock, stop at their endpoint, and replace a previous preview when another event is selected. Normal Solo/Mute, playback mode, and loop settings are retained. Seek, mode, or loop changes cancel the active preview. The inspector also provides a replay action.

## Install and verify

Run package installation through the deployment's resource-limited runner from the viewer directory. Use the same runner to create viewer/.venv before installation:

~~~sh
CPU_QUOTA=100% MEMORY_MAX=512M BUILD_JOBS=1 ../scripts/run_limited.sh \
  viewer/.venv/bin/python -m pip install --no-cache-dir --only-binary=:all: \
  -r viewer/requirements-dev.txt
CPU_QUOTA=100% MEMORY_MAX=512M BUILD_JOBS=1 ../scripts/run_limited.sh \
  viewer/.venv/bin/python -m pytest -q viewer/tests
~~~

See [../deploy/README.md](../deploy/README.md) for Linux packaging, import, authentication, segmented-audio installation, rollback, and deployment verification procedures.
