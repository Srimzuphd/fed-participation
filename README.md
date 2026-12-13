# fed-participation

Replication package for **Structural Limits of Model-Ranking Certification under Incomplete Federated Evaluation**.

- **Authors:** Sripada H. Ravindranath (`mzu250004272@mzu.edu.in`) and V. D. Ambeth Kumar (`ambeth@mzu.edu.in`, Corresponding Author)
- **Affiliation:** Department of Computer Science and Engineering, Mizoram University, Aizawl, India
- **Target Venues:** IEEE Transactions on Neural Networks and Learning Systems (primary); IEEE Transactions on Artificial Intelligence (secondary)
- **Repository:** `https://github.com/Srimzuphd/fed-participation`
- **License:** MIT (`LICENSE`)

## Key Verified Empirical Findings
- **Interval Contraction:** Drift-adjusted historical second-moment coupling ($C_3$) reduces mean 95% identification CI width by **84.72%** vs. unrestricted Manski bounds ($M_0$: `0.9433` -> `0.1441`) and by **65.53%** vs. global Lipschitz coupling ($C_0$: `0.4181` -> `0.1441`) across 10 held-out seeds ($N=10$, exact Wilcoxon $W=0.0$, Holm $p=0.00781$).
- **Certification Gap:** Strict real-data ranking certification succeeded in only **14 / 3,600** evaluations (`0.389%` pooled; seed mean `0.389% +/- 0.397%`), with **0 / 11,880** (`0.0%`) certifications below 50% paired participation mass and **0 / 3,600** wrong certifications.
- **Exact Barrier Decomposition:** $D/C = (D/A)(A/B)(B/C)$ spans `7.29x`--`29.02x` under $C_3$, with Lipschitz/moment relaxation ($D/A$) dominating 8/12 pairs (`52.5%`--`65.4%`) and within-client signed cancellation ($A/B$) dominating 4/12 pairs (`53.0%`--`68.2%`).
- **Evaluation Acquisition:** Under heterogeneous non-weight costs (`ExactRisk`), observable capacity-per-cost ($A_3$) achieves mean cost `20.4222` (`-8.74%` vs. weight selection $A_1$, `+1.94%` above exact $2^{|\mathcal{U}|}$ retrospective optimum $A_5^* = 20.0344$, `0/5,400` lower-bound violations).

## Repository Layout
- `src/`: Five original verified Python scripts (real-data evaluation, Monte Carlo stress tests, exact oracle reconciliation, figure/table generation, and 41-test verification suite).
- `configs/`: Frozen experimental configuration (`02_FROZEN_PROTOCOL_V1_1.json`), audit metadata, and runtime logs.
- `checkpoints/`: Three original NumPy model checkpoints (`D1_ACSIncome`, `D2_ACSEmployment`, `D3_ACSPublicCoverage`).
- `outputs/`: Seventeen verified CSV datasets backing every table and figure in the manuscript and supplementary material.
- `scripts/`: Standalone verification and reproduction entrypoints (`verify_artifacts.py`, `run_smoke_tests.py`, `reproduce_tables.py`, `reproduce_figures.py`).
- `tests/`: Automated `pytest` suite checking artifact integrity, decomposition identities, and statistical invariants.
- `docs/`: Protocol, reproducibility, mathematical assumptions, data provenance, results summary, limitations, privacy, and Zenodo release checklist.

## Quick Verification (CPU-Only, <10 Seconds)
```bash
pip install -r requirements.txt
python3 scripts/verify_artifacts.py
python3 scripts/run_smoke_tests.py
pytest -q
```
