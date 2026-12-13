# Reproducibility Guide

1. Install dependencies: `pip install -r requirements.txt` (exact tested versions in `requirements-lock.txt`).
2. Verify checksums and artifacts: `python3 scripts/verify_artifacts.py`.
3. Run fast smoke tests and unit tests: `python3 scripts/run_smoke_tests.py && pytest -q`.
4. Full CPU-only rerun (approx. 224 s wall time, ~4.5 GB peak RSS): execute scripts in `src/` sequentially.
