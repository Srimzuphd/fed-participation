# Zenodo & GitHub Release Checklist

- [x] Original 5 scripts, 3 checkpoints, frozen configs, and 17 CSV outputs preserved verbatim.
- [x] `LICENSE` (MIT), `CITATION.cff`, `.zenodo.json`, `pyproject.toml`, `requirements.txt`, `requirements-lock.txt` created.
- [x] `python3 scripts/verify_artifacts.py` passes.
- [x] `python3 scripts/run_smoke_tests.py` and `pytest -q` pass.
- [x] `SHA256SUMS.txt` verified 100%.
- [ ] Push to private GitHub repo `https://github.com/Srimzuphd/fed-participation`.
- [ ] Connect repo to Zenodo, make repo public upon publication, create release tag `v1.0.0`, and record minted Zenodo DOI in final manuscript.
