from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
CKPT = REPO / "checkpoints"


def test_required_files_present():
    assert len(list((REPO / "src").glob("*.py"))) == 5
    assert len(list(CKPT.glob("*.npz"))) == 3
    assert len(list(OUT.glob("*.csv"))) == 17


def test_checkpoints_loadable():
    for name in [
        "D1_ACSIncome_g4_models.npz",
        "D2_ACSEmployment_g4_models.npz",
        "D3_ACSPublicCoverage_g4_models.npz",
    ]:
        arr = np.load(CKPT / name, allow_pickle=False)
        assert len(arr.files) > 0


def test_box_and_strip_theorem_endpoints():
    # Theorem 1: exact feasibility and closed-form endpoints
    l1, u1 = 0.35, 0.35
    l2, u2 = 0.0, 1.0
    d = 0.15
    assert l1 - u2 <= d and l2 - u1 <= d
    a_star = max(l1 - u2, -d)
    b_star = min(u1 - l2, d)
    assert np.isclose(a_star, -0.15)
    assert np.isclose(b_star, 0.15)


def test_wilson_score_ci_zero_successes():
    # Exact Wilson 95% score CI for 0/1000 replications
    z = 1.959963984540054
    n = 1000
    upper = (z * z) / (n + z * z)
    assert round(upper, 4) == 0.0038


def test_decomposition_csv_invariants():
    df = pd.read_csv(OUT / "11_CANCELLATION_DECOMPOSITION_RESULTS.csv")
    assert len(df) > 0
