# Hosted Viewer Deployment Verification Checklist

Use this checklist (along with `deploy/verify_deployment.py` and `deploy/verify_playback.py`) whenever deploying or upgrading the inference-free hosted viewer:

- Viewer unit/API tests pass (`pytest viewer/tests`).
- Frontend TypeScript check and Vite production build pass with `VITE_BASE_PATH=/musicscope/`.
- VPS Python runtime is installed from pinned binary wheels (`viewer/requirements.lock`) with no ML dependencies.
- Unauthenticated HTTPS requests to HTML, API, audio, export, static assets, and `/source.tar.gz` all return `401`.
- Wrong HTTP Basic Auth credentials return `401`; valid credentials return `200`.
- Audio byte-range reads (`Range: bytes=0-127`) return `206` with exact requested byte counts.
- Disabled upload/inference route (`POST /api/jobs`) returns `405`.
- Authenticated cross-origin mutations return `403`; stale annotation revisions return `409`.
- Reversible edit check (add + delete a temporary event) leaves original events intact and advances the revision audit cleanly.
- Existing unrelated routes on the host remain unaffected and Nginx reloads cleanly after `nginx -t`.
- Credentials are generated on the host and stored outside the repository with `0600` permissions; never commit secrets or host-specific URLs.
- Automated HTTP checks do not replace interactive browser playback and audio-device latency verification.
