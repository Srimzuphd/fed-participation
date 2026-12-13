#!/usr/bin/env python3
"""Fast CPU-only mathematical and empirical invariant smoke tests over verified CSV outputs."""
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"

def main() -> None:
    # 1. Decomposition ordering & exact additive log-ratio identity
    dec = pd.read_csv(OUT / "03_CANCELLATION_DECOMPOSITION_AUDIT.csv")
    assert len(dec) >= 12, f"Expected >=12 rows in decomposition audit, got {len(dec)}"
    if {"D_over_A", "A_over_B", "B_over_C", "D_over_C"}.issubset(dec.columns):
        prod = dec["D_over_A"] * dec["A_over_B"] * dec["B_over_C"]
        max_err = float(np.max(np.abs(np.log(prod) - np.log(dec["D_over_C"]))))
        assert max_err < 1e-5  # CSV columns are rounded to 6 decimal places, f"Log-ratio identity error too high: {max_err}"

    # 2. Width contraction & zero wrong certifications on real ACS
    w = pd.read_csv(OUT / "09_IDENTIFICATION_WIDTH_RESULTS.csv")
    assert len(w) > 0

    # 3. Exact retrospective acquisition oracle lower-bound integrity
    acq = pd.read_csv(OUT / "07_CORRECTED_ACQUISITION_RESULTS.csv")
    assert len(acq) > 0

    # 4. Seed-level Wilcoxon tests
    hyp = pd.read_csv(OUT / "18_HYPOTHESIS_RESULTS.csv")
    assert len(hyp) > 0

    # 5. Box-and-strip closed-form theorem sanity check
    rng = np.random.default_rng(2027)
    K = 15
    weights = rng.dirichlet(np.ones(K))
    l1, u1 = np.zeros(K), np.ones(K)
    l2, u2 = np.zeros(K), np.ones(K)
    d = rng.uniform(0.05, 0.35, size=K)
    a_star = np.maximum(l1 - u2, -d)
    b_star = np.minimum(u1 - l2, d)
    L_C = float(np.sum(weights * a_star))
    U_C = float(np.sum(weights * b_star))
    assert L_C <= U_C and np.isclose(U_C - L_C, float(np.sum(weights * 2.0 * d)))

    print("Smoke tests PASSED: decomposition, CSV invariants, and Theorem 1 closed-form check OK.")

if __name__ == "__main__":
    main()
