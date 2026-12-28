# Security Policy

## Supported Versions

Security fixes are applied to the `main` branch.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub's private vulnerability reporting feature (**Security -> Advisories -> Report a vulnerability** on this repository). Include:

- A description of the issue and affected component (`backend`, `viewer`, `frontend`, `scripts`, or `deploy`).
- Minimal reproduction steps or proof of concept.
- Any suggested mitigation or patch.

We aim to acknowledge reports within 7 days and coordinate disclosure once a fix is available.

## Security Model & Deployment Boundaries

- **Local Analyzer (`backend/`):** Designed strictly for loopback (`127.0.0.1` / `localhost`) single-user local execution. It enforces `TrustedHostMiddleware` and `Origin` checks and should **not** be exposed directly to the public internet.
- **Hosted Viewer (`viewer/`):** Designed to sit behind a TLS-terminating reverse proxy (such as Nginx) with HTTP Basic Authentication on every route. Uploads and ML inference are permanently disabled (`405`), `Host` and `Origin` headers are strictly validated against `MUSICSCOPE_ORIGIN` / `MUSICSCOPE_ALLOWED_ORIGINS`, and private host paths are stripped from API responses.
- **Credentials & Assets:** Keep `.htpasswd`, `access.json`, TLS keys, and user audio outside the repository with restrictive file permissions (`0600` / `0640`).
