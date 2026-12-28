# MusicScope Linux Viewer Deployment

This guide covers the inference-free hosted review viewer and the Linux frontend release workflow. Full-song model inference remains local; only a bundle that a user explicitly exports is transferred to the viewer.

A dedicated virtual host such as `https://musicscope.example.com/musicscope/` is recommended so MusicScope has an isolated origin and TLS certificate. Set `MUSICSCOPE_ORIGIN` (and optionally comma-separated `MUSICSCOPE_ALLOWED_ORIGINS`) in `deploy/musicscope.service` to match your public hostname.

## Layout and access control

The production layout uses these paths; change the service and Nginx configuration together if you choose different roots:

- Linux development checkout: `~/musicScope` (or another project directory).
- Production releases: `/opt/musicscope/releases/<release>`, selected atomically through `/opt/musicscope/current`.
- Python 3.10 viewer environment: `/opt/musicscope/.venv`; it contains no ML libraries.
- Imported job data and SQLite edits: `/var/lib/musicscope`, owned by the non-login `musicscope` account.
- Public base path: `/musicscope`, configurable as `MUSICSCOPE_PUBLIC_BASE`. Allowed browser origins and Host headers are configured via `MUSICSCOPE_ORIGIN` and `MUSICSCOPE_ALLOWED_ORIGINS` (loopback hosts remain allowed for local checks).
- Viewer service: one worker at `127.0.0.1:8766`, managed by systemd with a 256 MiB memory cap, 25% of one CPU, and no access to home directories.
- Nginx terminates HTTPS and requires HTTP Basic Authentication on every viewer path, including static assets, APIs, audio, exports, and the protected source offer.

Use a configurable host in commands, for example `VPS_HOST=<your-vps-host>`. The corresponding public URL is `https://<your-vps-host>/musicscope/`. Keep passwords and password hashes in the host's external credential store and protected system configuration; never put credential values in the repository, logs, archives, or shared notes. The viewer backend does not configure or store a password.

## Publish a local analysis

Use the Linux-authored `scripts/export_preview.py` utility from the Windows MusicScope Python environment. Invoke it through the existing Windows resource-limited runner with a completed job directory and a new output directory. It copies the original MP3, encodes available stems at 192 kbps, and checks that each MP3 decodes to the original sample count. It exports annotations and a hash manifest; WAV files and model weights remain local.

Transfer the generated archive to the server:

~~~sh
VPS_HOST=<your-vps-host>
VPS_USER=<your-ssh-user>
scp <job-bundle.tar.gz> "$VPS_USER@$VPS_HOST":~/musicscope/incoming/
~~~

On the server, import the bundle:

~~~sh
sudo python3 /opt/musicscope/current/deploy/import_bundle.py \
  ~/musicscope/incoming/<job-bundle.tar.gz> \
  --data /var/lib/musicscope --owner musicscope
~~~

Importing a job ID that already exists returns `existing_preserved`; it does not overwrite hosted edits. Use a new ID for a new analysis. Viewer edits are stored on the VPS and can be downloaded as JSON or CSV. Annotation synchronization back to the local analyzer is not automatic.

## Build and release on Linux

Build only on the Linux development host. Install Node.js and npm on the user's PATH before running these commands. The Linux resource-limited runner uses systemd user scopes, explicit CPU and memory caps, no swap, and a bounded job count:

~~~sh
cd ~/musicScope/frontend
BUILD_JOBS=2 CPU_QUOTA=200% MEMORY_MAX=2G ../scripts/run_limited.sh env VITE_BASE_PATH=/musicscope/ npm ci --no-audit --no-fund
BUILD_JOBS=2 CPU_QUOTA=200% MEMORY_MAX=2G ../scripts/run_limited.sh env VITE_BASE_PATH=/musicscope/ npm run build
cd ..
BUILD_JOBS=2 CPU_QUOTA=200% MEMORY_MAX=2G scripts/run_limited.sh python3 scripts/package_release.py
~~~

The release package includes a protected source.tar.gz source offer and excludes songs, annotations, model files, environments, and passwords. Use `viewer/requirements.lock` on the VPS with Python 3.10 markers. Install only wheel packages under the verified systemd CPU/memory limits. Do not compile the frontend on the small VPS.

## Segmented playback (2026-11-01)

The hosted viewer accepts optional `playback.json` alongside imported immutable results. This file is projected into API responses without changing annotation revisions. Audio is served through authenticated `/api/jobs/<id>/audio/<stem>/segments/<index>` routes under the existing reverse-proxy prefix.

Create the assets with the Linux-authored `scripts/export_segmented.py` utility in the existing local audio environment. Run it through the Windows resource-limited launcher (12% CPU, 2 GiB aggregate memory, two workers). Each playable interval is four seconds with MP3 encoder context guards. The exporter decodes every output and verifies its exact sample count. Use `--self-test` to check impulse/marker alignment before exporting. Source WAV files and predictions are unchanged.

~~~powershell
python scripts/run_limited.py --memory-mb 2048 --cpu-percent 12 --parallelism 2 -- .venv/Scripts/python.exe scripts/export_segmented.py --input-dir <completed-job> --output-dir <new-export-job> --archive <new-segment-archive.tar.gz> --workers 2
~~~

Transfer the archive to the host and install it under the verified VPS resource limits:

~~~sh
python3 deploy/import_segments.py <segment-archive.tar.gz> --data /var/lib/musicscope --owner musicscope
~~~

The importer checks safe paths, exact track coverage, and SHA-256 for each new segment. It installs audio before atomically publishing `playback.json`, refuses to replace an existing playback generation, and never writes annotations or SQLite state.

The browser shares one audio clock across all tracks. If a segment group is missing, the playhead holds at the last complete boundary until all tracks can resume together. Pause, seek, and playback-mode changes retain the current song's cache; changing songs clears it. Decoded audio cache targets 64 MiB plus scheduled or in-flight buffers.

Keep full MP3s during rollout for rollback. After segmented playback and access control are verified, remove only the derived full-MP3 copies for that job to avoid storing duplicate hosted audio. Keep the original bundle and WAV files locally; `bundle.json` remains the historical import manifest. Rolling back to the older whole-file player also requires restoring those five MP3s from the local bundle. Do not restore or overwrite annotation SQLite files as part of a playback rollback.

Run `deploy/verify_playback.py --base-url https://<your-vps-host>/musicscope --job-id <job-id> --credentials-file <access.json>` locally for a read-only HTTPS check; credentials stay in memory. It reports the bytes and time to download the first four segments, not measured browser-to-speaker latency. Browser audio timing tests use a fake `AudioContext` and do not replace listening in a real browser.

## Reviewing a song

The timeline opens fitted to the song. **Fit** restores the full-song view. Use Ctrl + scroll over the tracks to zoom around the pointer, or use the zoom slider. The compact Original waveform above the ruler shows the current zoom window. Drag that window to browse another section. Drag the time ruler to set a loop and use the loop chip to clear it. Drag a waveform lane to pan when zoomed in. Use Solo and Mute in Stems mode.

Kick, Snare, and Hi-hat annotations appear in separate rows over the drum stem. Nearby hits appear as a group until zoom gives them at least six pixels of horizontal separation. Click a group to zoom in or choose from hits at the same time. Drum Solo and Mute affect the entire drum stem. Only separated stems appear in the timeline.

The ruler progressively reveals beats, eighth notes, and bar counts as you zoom. After confirming bar 1, use **Bars** or **Time** to choose the ruler units. An assumed 4/4 reference count is labeled alongside the meter when the first predicted downbeat is available. To confirm a bar grid, choose **Set bar 1**, click a beat on the ruler, choose the meter, and apply it.

The hit legend explains bright individual hits, outlined verified hits, and dim striped groups. Amber ruler ticks flag unverified detections with a supplied score below 0.6. **Next uncertain** visits these events in chronological order and wraps to the beginning. This is a review threshold for uncalibrated scores. The tempo controls switch the displayed estimate between half, original, and double readings.

Select an event to audition the corresponding stem and open the inspector. Drum previews include any concurrent sounds in the drum stem. They start 80 ms before the event and play through 650 ms after it. Other activity previews are capped at three seconds. Use the inspector to correct, verify, replay, or delete an event. Preview clips share the existing audio cache and clock. Choose **Export** to download the saved annotations as CSV or JSON.

## Deployment checks and rollback

Verify that unauthenticated HTML, assets, source, API, MP3, and export URLs return 401; an incorrect password also returns 401; authenticated content returns 200; and audio Range requests return 206. Upload/inference requests must return 405. An authenticated cross-origin edit must fail, and a stale annotation revision must return 409.

Keep the pre-deployment Nginx site backup. The edge-configuration utility uses atomic replacement and restores changed configuration on write, test, or reload failures. Keep unrelated site routes separate from the MusicScope viewer.
