# Contributing to MusicScope

Thank you for considering contributing to MusicScope. This project combines local MIR (Music Information Retrieval) analysis, an interactive web review studio, and the Stage MV rendering engine.

## Code of Conduct

Participation in this project is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/SSK015/MusicScope.git
   cd MusicScope
   ```
2. Set up the Python 3.10–3.12 virtual environment (Windows users can run `.\scripts\setup.ps1 -Device cuda` or `-Device cpu`; Linux/macOS users can install PyTorch/torchaudio and `pip install -r requirements.txt`).
3. Install frontend dependencies with Node.js 22+:
   ```bash
   cd frontend
   npm ci
   ```
4. For the native GPU Stage MV renderer, multi-instrument transcription, and adaptive local lyrics, install the Stage extras:
   ```bash
   pip install -r requirements-stage.txt
   ```

## Running the Test Suite

Run all checks locally before opening a pull request:

```bash
# Backend unit & API tests
pytest tests/

# Linux deploy importer tests (Linux/macOS)
pytest deploy/test_import_segments.py

# Inference-free hosted viewer tests
PYTHONPATH=viewer pytest viewer/tests

# Frontend & Stage scene tests + production build
cd frontend && npm test && npm run build

# English-only first-party source check
python scripts/check_english.py
```

## Engineering Conventions

- **English-only first-party source:** All code, comments, UI text, tests, and documentation must be in English (`scripts/check_english.py` enforces this in CI).
- **Preserve original-time invariants:** Do not silently quantize event timestamps to the beat grid, merge simultaneous drum classes, or fabricate meter/confidence claims.
- **No copyrighted media, weights, or secrets:** Never commit commercial audio, video exports, pretrained checkpoints, credentials, or host-specific IPs/domains. Use programmatically generated synthetic fixtures or verified Public Domain / CC0 recordings for local testing.
- **Document third-party licenses:** Any new package or model must distinguish between code license and pretrained-weight license in [THIRD_PARTY.md](THIRD_PARTY.md) and [docs/RESEARCH.md](docs/RESEARCH.md).

## Licensing

MusicScope is licensed under **AGPL-3.0-only** ([LICENSE](LICENSE)). By submitting a pull request, you agree that your contributions will be licensed under the same terms.
