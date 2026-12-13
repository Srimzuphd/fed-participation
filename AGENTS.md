# AGENTS.md — Repository Maintenance Rules (`fed-participation`)

- Preserve original filenames in `src/`, `checkpoints/`, `configs/`, and `outputs/`.
- Never alter numerical values in `outputs/` or `checkpoints/` without rerunning the full experimental suite and updating `SHA256SUMS.txt`.
- Run `python3 scripts/verify_artifacts.py` and `pytest -q` before tagging any Zenodo release.
- Raw ACS 2018 Census files must not be committed; download programmatically via `folktables`.
