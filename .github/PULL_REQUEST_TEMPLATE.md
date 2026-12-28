## Summary

<!-- Briefly describe what this pull request changes and why. -->

## Type of Change

- [ ] Bug fix
- [ ] New feature / enhancement
- [ ] Performance improvement
- [ ] Documentation / third-party notices
- [ ] Refactoring / tests

## Verification Checklist

- [ ] Backend tests pass (`pytest tests/`) and Linux deploy tests pass where applicable (`pytest deploy/test_import_segments.py`)
- [ ] Hosted viewer tests pass (`PYTHONPATH=viewer pytest viewer/tests`)
- [ ] Frontend & Stage scene tests and build pass (`cd frontend && npm test && npm run build`)
- [ ] English-only first-party source check passes (`python scripts/check_english.py`)
- [ ] No copyrighted audio files, rendered videos, model weights, secrets, or personal hostnames are included
- [ ] Updated `THIRD_PARTY.md` and `docs/RESEARCH.md` if any dependency or model changed
