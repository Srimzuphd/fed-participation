# Structural Limits of Model-Ranking Certification under Incomplete Federated Evaluation

**Research Portfolio 2027 — Paper 01/10 (`fed-participation`)**  
**Authors:** Sripada H. Ravindranath (`mzu250004272@mzu.edu.in`), V. D. Ambeth Kumar (`ambeth@mzu.edu.in`, Corresponding Author)  
**Affiliation:** Department of Computer Science and Engineering, Mizoram University, Aizawl, India  
**Target Venues:** IEEE Transactions on Neural Networks and Learning Systems (primary); IEEE Transactions on Artificial Intelligence (secondary)

## Overview & Scientific Findings

This repository contains the verified implementation, frozen clipped logistic regression checkpoints, frozen experimental configurations, 17 generated CSV result files, and automated reproducibility tests for *Structural Limits of Model-Ranking Certification under Incomplete Federated Evaluation*.

- **Principal Result:** Client-specific second-moment Lipschitz coupling reduces the population risk-difference identification interval width by **84.72%** relative to the unrestricted Manski baseline, yet achieves only **0.389%** real-data ranking certification across the confirmatory evaluation grid.
- **Negative Finding (Participation Threshold):** **Zero** real-data model-ranking certifications occurred below **50%** paired participation mass. Within-client signed cancellation constitutes a structural limitation of absolute-value Lipschitz-coupled identification regions under the specified information constraints (not a universal impossibility theorem for all identification structures).
- **Dataset Provenance:** All three empirical tasks (`D1_ACSIncome`, `D2_ACSEmployment`, and `D3_ACSPublicCoverage`) are drawn from the same 2018 1-Year U.S. Census ACS PUMS source across a fixed 15-state federation via `folktables`. `ACSPublicCoverage` is an additional hold-out task from the same ACS source, not an independent external dataset.

## Repository Structure

```text
fed-participation/
├── src/                                 # 5 original Python scripts (path-parameterized, unchanged algorithms)
├── configs/                             # 3 frozen JSON protocol & runtime metadata files
├── checkpoints/                         # 3 frozen NumPy (.npz) clipped logistic regression checkpoints
├── outputs/                             # 17 frozen CSV result files (exact bytes preserved)
├── scripts/                             # verify_artifacts.py, run_smoke_tests.py, reproduce_tables.py, reproduce_figures.py
├── tests/                               # Automated T01–T20 test suite & test_status_registry.json
├── docs/                                # Protocol, assumptions, provenance, results, limitations, privacy & release docs
├── .github/workflows/ci.yml             # Lightweight Python 3.11 CI (Mode A verification)
├── SHA256SUMS_BASELINE_c605356.txt      # Historical baseline checksums from base commit c605356
├── SHA256SUMS_FROZEN_ARTIFACTS.txt      # Immutable checksums for 23 frozen scientific files (checkpoints/configs/outputs)
└── SHA256SUMS.txt                       # Current full-repository SHA-256 manifest
```

## Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For exact pinned library versions used during verification, use `pip install -r requirements-lock.txt`.

## Execution Modes

### MODE A — VERIFY (Tested & CI-Verified, Offline)
Validates all frozen checkpoints, 17 CSV outputs, SHA-256 manifests, mathematical invariants, and regenerates all publication LaTeX tables and PDF/PNG figures from `outputs/*.csv` without downloading Census microdata or retraining models.

- **Exact commands:**
  ```bash
  python3 -m py_compile src/*.py scripts/*.py tests/*.py
  python3 scripts/verify_artifacts.py
  python3 scripts/run_smoke_tests.py
  pytest -q
  python3 scripts/reproduce_tables.py --out-dir build
  python3 scripts/reproduce_figures.py --out-dir build
  ```
- **Python version & dependencies:** Python `3.11+`; `numpy`, `pandas`, `scipy`, `matplotlib`, `pytest` (`requirements.txt`).
- **Required inputs:** Tracked files in `checkpoints/`, `configs/`, and `outputs/`.
- **Expected outputs:** Verification logs, `pytest` `20/20` passing tests (`T01–T20`), and regenerated tables/figures under `build/tables/` and `build/figures/`.
- **Network requirements:** None (100% offline).
- **Approximate resources:** `< 15 s` wall time, `< 500 MB` RAM, CPU-only.
- **Limitations:** Verifies frozen outputs and regenerates tables/figures; does not re-download ACS microdata or retrain models.
- **Success criteria:** Exit code `0` on all commands; `23/23` frozen artifact hashes unchanged; `0` test failures.

### MODE B — REPRODUCE FROM CHECKPOINTS (Requires External ACS Data)
Loads the three frozen `.npz` checkpoints in `checkpoints/` and re-evaluates empirical participation/coupling/acquisition audits against 2018 1-Year U.S. Census ACS PUMS microdata fetched via `folktables`.

- **Exact commands:**
  ```bash
  export FED_PARTICIPATION_ROOT="$(pwd)"
  export FED_PARTICIPATION_OUT_DIR="$(pwd)/build/mode_b_outputs"
  export FED_PARTICIPATION_CKPT_DIR="$(pwd)/checkpoints"
  export FED_PARTICIPATION_DATA_CACHE="$(pwd)/data_cache"
  mkdir -p "$FED_PARTICIPATION_OUT_DIR" "$FED_PARTICIPATION_DATA_CACHE"
  python3 src/run_g5_audits_and_oracle.py
  ```
- **Python version & dependencies:** Python `3.11`; `requirements-lock.txt` plus `folktables`.
- **Required inputs:** `checkpoints/*.npz`, `outputs/11_CANCELLATION_DECOMPOSITION_RESULTS.csv`, `outputs/13_ACQUISITION_RESULTS.csv`, and live `folktables` ACS 2018 1-Year data download.
- **Expected outputs:** Regenerated cancellation audit (`03_CANCELLATION_DECOMPOSITION_AUDIT.csv`), corrected acquisition oracle results (`07_CORRECTED_ACQUISITION_RESULTS.csv`), and seed-level effects (`05_SEED_LEVEL_EFFECTS.csv`).
- **Network requirements:** Outbound HTTPS access to U.S. Census Bureau / `folktables` mirror.
- **Approximate resources:** ~`2–3 minutes` wall time, up to `4.5 GB` peak RAM (measured peak RSS: `4495.43 MB`), CPU-only.
- **Limitations:** Not executed in CI due to external dataset download size and memory footprint. Floating-point results across different BLAS/NumPy builds should be compared within numerical tolerance rather than expecting bit-for-bit CSV hashes.
- **Success criteria:** Regenerated summary statistics match frozen `outputs/` within floating-point tolerance (`<= 1e-5` on 6-decimal CSV columns).

### MODE C — FULL REPRODUCTION (End-to-End Training & Confirmatory Suite)
Re-trains the clipped logistic regression models and runs the full confirmatory real-data and stress-test protocol from `configs/02_FROZEN_PROTOCOL_V1_1.json`.

- **Exact commands:**
  ```bash
  export FED_PARTICIPATION_ROOT="$(pwd)"
  export FED_PARTICIPATION_OUT_DIR="$(pwd)/build/mode_c_outputs"
  export FED_PARTICIPATION_CKPT_DIR="$(pwd)/build/mode_c_checkpoints"
  export FED_PARTICIPATION_DATA_CACHE="$(pwd)/data_cache"
  mkdir -p "$FED_PARTICIPATION_OUT_DIR" "$FED_PARTICIPATION_CKPT_DIR" "$FED_PARTICIPATION_DATA_CACHE"
  python3 src/run_g4_confirmatory_real.py
  python3 src/run_g4_stress_and_tests.py
  ```
- **Python version & dependencies:** Python `3.11.2` (reference environment: Linux x86_64 glibc 2.36); `requirements-lock.txt` plus `folktables`.
- **Required inputs:** Frozen protocol `configs/02_FROZEN_PROTOCOL_V1_1.json` and live `folktables` ACS 2018 1-Year data download.
- **Expected outputs:** Newly trained `.npz` checkpoints and full confirmatory/stress CSV suite in `$FED_PARTICIPATION_OUT_DIR`.
- **Network requirements:** Outbound HTTPS access for `folktables` ACS 2018 1-Year PUMS data.
- **Approximate resources (measured in `configs/25_RUNTIME_AND_MEMORY.json`):** `223.72 s` total wall time (`19.62 s` model training + `219.80 s` real-data evaluation + `3.92 s` stress tests), `242.36 s` CPU time, `4495.43 MB` peak RSS, CPU-only.
- **Limitations:** Not executed during repository initialization or CI. Note that two historical internal pre-publication files referenced in optional sub-checks (`PAPER01_G3_.../16_MODEL_CHECKPOINTS` and `PAPER01_G1R_.../verify_g1r_math.py`) are not bundled in this public software repository; similarly, `src/run_g5_tests_t01_t41.py` checks internal G5 markdown audit documents not shipped here. Bit-for-bit binary equality across different CPU/BLAS/library versions is not claimed.
- **Success criteria:** Confirm width reduction (`84.72%`), real-data certification rate (`0.389%`), and `0%` certification below `50%` paired participation within numerical tolerance.

## Licensing

- **Repository Software (`src/`, `scripts/`, `tests/`):** Licensed under the **MIT License** (see `LICENSE`).
- **Third-Party Dependencies & External Data:** Upstream packages (`numpy`, `pandas`, `scipy`, `matplotlib`, `folktables`, `pytest`) and U.S. Census Bureau ACS PUMS microdata remain subject to their respective upstream licenses and terms of use; MIT does not supersede third-party licenses.
- **Generated Result CSVs & Checkpoints:** Included for academic verification and reproducibility; no separate CC BY 4.0 data license is asserted unless explicitly authorized by the authors in a future release.

## Citation & Zenodo Archival Status

See `CITATION.cff` and `.zenodo.json` for structured metadata. This repository is prepared for future Zenodo archival under proposed tag `v1.0.0` (*FedParticipation v1.0.0 — Reproducibility Package*), but **no GitHub release or Zenodo DOI has been published yet**.
