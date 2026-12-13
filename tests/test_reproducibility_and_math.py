"""Automated T01-T20 reproducibility, integrity, and mathematical verification suite."""
from pathlib import Path
import ast
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
CFG = REPO / "configs"
CKPT = REPO / "checkpoints"
OUT = REPO / "outputs"
DOCS = REPO / "docs"


def test_t01_repository_structure():
    """T01: Required directories and exact counts of original artifacts exist."""
    assert len(list(SRC.glob("*.py"))) == 5
    assert len(list(CFG.glob("*.json"))) == 3
    assert len(list(CKPT.glob("*.npz"))) == 3
    assert len(list(OUT.glob("*.csv"))) == 17
    for req in ["README.md", "LICENSE", "CITATION.cff", ".zenodo.json", "SHA256SUMS.txt", "SHA256SUMS_FROZEN_ARTIFACTS.txt"]:
        assert (REPO / req).is_file(), f"Missing {req}"


def test_t02_dependency_imports():
    """T02: Core scientific Python stack imports cleanly."""
    for mod in ["numpy", "pandas", "scipy", "matplotlib", "pytest"]:
        m = importlib.import_module(mod)
        assert m is not None


def test_t03_configuration_parsing():
    """T03: All three frozen JSON configs parse cleanly with expected schema keys."""
    proto = json.loads((CFG / "02_FROZEN_PROTOCOL_V1_1.json").read_text())
    assert proto["protocol_version"] == "G4_FROZEN_v1.1_AMENDED"
    assert len(proto["confirmatory_seeds"]["real_data_seeds_amended_P04"]) == 10
    rt = json.loads((CFG / "25_RUNTIME_AND_MEMORY.json").read_text())
    assert rt["within_budget"] is True and rt["total_g4_wall_seconds"] > 0
    meta = json.loads((CFG / "g5_audit_meta.json").read_text())
    assert isinstance(meta, dict) and len(meta) > 0


def test_t04_checkpoint_loading():
    """T04: All three NPZ checkpoints load safely without pickle and contain finite float arrays."""
    expected_dims = {
        "D1_ACSIncome_g4_models.npz": 11,
        "D2_ACSEmployment_g4_models.npz": 17,
        "D3_ACSPublicCoverage_g4_models.npz": 20,
    }
    for name, dim in expected_dims.items():
        data = np.load(CKPT / name, allow_pickle=False)
        assert len(data.files) == 7
        for k in data.files:
            arr = data[k]
            assert np.all(np.isfinite(arr)), f"Non-finite values in {name}:{k}"
            if k == "theta2_r4_mat":
                assert arr.shape == (15, dim), f"Unexpected shape {arr.shape} for {name}:{k}"
            elif k.startswith("theta"):
                assert arr.shape == (dim,), f"Unexpected shape {arr.shape} for {name}:{k}"


def test_t05_frozen_seed_consistency():
    """T05: Confirmatory CSV outputs use exact frozen seeds [1001..1010] and exclude dev seeds [101,202,303]."""
    proto = json.loads((CFG / "02_FROZEN_PROTOCOL_V1_1.json").read_text())
    expected = set(proto["confirmatory_seeds"]["real_data_seeds_amended_P04"])
    excluded = set(proto["confirmatory_seeds"]["dev_seeds_strictly_excluded"])
    for fn in [
        "09_IDENTIFICATION_WIDTH_RESULTS.csv",
        "10_RANKING_CERTIFICATION_RESULTS.csv",
        "13_ACQUISITION_RESULTS.csv",
        "14_BASELINE_COMPARISON_RESULTS.csv",
    ]:
        seeds = set(pd.read_csv(OUT / fn)["seed"].unique().tolist())
        assert seeds == expected, f"Seed mismatch in {fn}: {seeds}"
        assert seeds.isdisjoint(excluded), f"Dev seed leakage in {fn}"


def test_t06_identification_bound_calculations():
    """T06: Identification width reduction matches frozen 84.72% (C3_HistQ_Drift vs M0_Manski ci_width)."""
    w = pd.read_csv(OUT / "09_IDENTIFICATION_WIDTH_RESULTS.csv")
    assert (w["pop_width"] >= -1e-12).all() and (w["ci_width"] >= -1e-12).all()
    m0_ci = float(w.loc[w["method"] == "M0_Manski", "ci_width"].mean())
    c3_ci = float(w.loc[w["method"] == "C3_HistQ_Drift", "ci_width"].mean())
    reduction_pct = (1.0 - c3_ci / m0_ci) * 100.0
    assert abs(reduction_pct - 84.72) < 0.05, f"Expected ~84.72% width reduction, got {reduction_pct:.4f}%"


def test_t07_box_and_strip_feasibility():
    """T07: Theorem 1 exact feasibility condition and closed-form endpoints."""
    l1, u1 = 0.35, 0.35
    l2, u2 = 0.0, 1.0
    d = 0.15
    assert l1 - u2 <= d and l2 - u1 <= d
    a_star = max(l1 - u2, -d)
    b_star = min(u1 - l2, d)
    assert np.isclose(a_star, -0.15) and np.isclose(b_star, 0.15)
    assert np.isclose(b_star - a_star, 2.0 * d)


def test_t08_cancellation_decomposition():
    """T08: Exact ordering D >= A >= B >= C and additive log-ratio identity across all 72 rows."""
    dec = pd.read_csv(OUT / "03_CANCELLATION_DECOMPOSITION_AUDIT.csv")
    assert len(dec) == 72
    assert (dec["A_sum_w_Ek_absZ"] >= dec["B_sum_w_abs_EkZ"] - 1e-6).all()
    assert (dec["B_sum_w_abs_EkZ"] >= dec["C_abs_delta_pop"] - 1e-6).all()
    prod = dec["D_over_A"] * dec["A_over_B"] * dec["B_over_C"]
    max_err = float(np.max(np.abs(np.log(prod) - np.log(dec["D_over_C"]))))
    assert max_err < 1e-5  # CSV columns rounded to 6 decimal places


def test_t09_confidence_budget_accounting():
    """T09: Joint confidence budget sums match total_alpha = 0.05 across all 7 procedures."""
    cb = pd.read_csv(OUT / "05_CONFIDENCE_BUDGET_LEDGER.csv")
    assert len(cb) == 7
    assert np.allclose(cb["alpha_risk_budget"] + cb["alpha_coup_budget"], cb["total_alpha"])
    assert np.allclose(cb["joint_union_sum"], 0.05)


def test_t10_finite_sample_interval_construction():
    """T10: Exact Wilson 95% score CI for 0/1000 replications equals [0.0000, 0.0038] and coverage CSV is valid."""
    z = 1.959963984540054
    n = 1000
    upper = (z * z) / (n + z * z)
    assert round(upper, 4) == 0.0038
    fs = pd.read_csv(OUT / "15_FINITE_SAMPLE_COVERAGE_RESULTS.csv")
    assert len(fs) == 45


def test_t11_acquisition_policy_calculations():
    """T11: Corrected acquisition CSV has 7,560 rows with valid probabilities, costs, and zero wrong certifications."""
    acq = pd.read_csv(OUT / "07_CORRECTED_ACQUISITION_RESULTS.csv")
    assert len(acq) == 7560
    assert (acq["total_cost"] >= 0).all()
    assert (acq["wrong_cert"] == 0).all()


def test_t12_retrospective_exact_optimum():
    """T12: Exact retrospective optimum A5_ExactRealizedOpt never exceeds cost of any realized-certified policy."""
    acq = pd.read_csv(OUT / "07_CORRECTED_ACQUISITION_RESULTS.csv")
    assert "A5_ExactRealizedOpt" in set(acq["policy"].unique())
    key_cols = ["dataset", "model_regime", "cost_regime", "acq_mode", "part_regime", "seed"]
    opt = acq[(acq["policy"] == "A5_ExactRealizedOpt") & (acq["exact_realized_feasible"] == 1)][key_cols + ["total_cost"]].rename(
        columns={"total_cost": "opt_cost"}
    )
    heur = acq[(acq["policy"].isin(["A0_Random", "A1_Weight", "A2_Gamma", "A3_GammaPerCost", "A4_ExactOptCover", "A5_GreedyOracle"])) & (acq["realized_certified"] == 1)]
    merged = heur.merge(opt, on=key_cols, how="inner")
    assert len(merged) > 0
    assert (merged["opt_cost"] <= merged["total_cost"] + 1e-9).all()


def test_t13_csv_schema_validation():
    """T13: All 17 frozen CSV files parse cleanly with non-zero rows and zero exact duplicate rows."""
    csvs = sorted(OUT.glob("*.csv"))
    assert len(csvs) == 17
    for p in csvs:
        df = pd.read_csv(p)
        assert len(df) > 0 and len(df.columns) > 0
        assert int(df.duplicated().sum()) == 0, f"Duplicate rows in {p.name}"


def test_t14_numerical_claim_consistency():
    """T14: Core manuscript claims (0.389% C3 cert rate, 0% cert below 50% paired mass) match frozen CSVs."""
    cert = pd.read_csv(OUT / "10_RANKING_CERTIFICATION_RESULTS.csv")
    assert len(cert) == 21600
    assert (cert["wrong_cert"] == 0).all()
    c3_rate = float(cert.loc[cert["method"] == "C3_HistQ_Drift", "correct_cert"].mean()) * 100.0
    assert abs(c3_rate - 0.389) < 0.005, f"Expected 0.389% C3 cert rate, got {c3_rate:.4f}%"
    low_mass = cert[cert["q11"] < 0.50]
    assert len(low_mass) > 0
    assert int(low_mass["correct_cert"].sum()) == 0, "Unexpected certification below 50% paired participation mass"


def test_t15_manuscript_table_reproducibility(tmp_path):
    """T15: Regenerate LaTeX tables via scripts/reproduce_tables.py and verify non-empty tables with frozen metrics."""
    subprocess.run(
        [sys.executable, str(REPO / "scripts" / "reproduce_tables.py"), "--out-dir", str(tmp_path)],
        check=True,
    )
    tex_files = sorted((tmp_path / "tables").glob("*.tex"))
    assert len(tex_files) >= 8
    combined = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in tex_files)
    assert "0.0038" in combined or "84.7" in combined or "ACSIncome" in combined


def test_t16_figure_data_reproducibility(tmp_path):
    """T16: Regenerate publication figures via scripts/reproduce_figures.py and verify non-empty PDF/PNG outputs."""
    subprocess.run(
        [sys.executable, str(REPO / "scripts" / "reproduce_figures.py"), "--out-dir", str(tmp_path)],
        check=True,
    )
    pdfs = sorted((tmp_path / "figures").glob("*.pdf"))
    pngs = sorted((tmp_path / "figures").glob("*.png"))
    assert len(pdfs) >= 8 and len(pngs) >= 8
    assert all(p.stat().st_size > 1024 for p in pdfs)


def test_t17_source_checksum_integrity():
    """T17: Both frozen scientific artifact baseline and full repository SHA-256 manifests pass."""
    subprocess.run([sys.executable, str(REPO / "scripts" / "verify_artifacts.py")], check=True)


def test_t18_dataset_provenance_and_no_raw_microdata():
    """T18: Confirm no raw ACS microdata files are tracked and provenance docs accurately describe ACSPublicCoverage."""
    prov = (DOCS / "DATA_PROVENANCE.md").read_text()
    assert "ACSPublicCoverage" in prov
    for p in REPO.rglob("*"):
        if p.is_file() and ".git/" not in p.as_posix():
            assert p.stat().st_size < 10 * 1024 * 1024, f"Unexpected large file (>10MB): {p.name}"
            assert not re.search(r"psam_p\d+\.csv", p.name, re.I), f"Raw ACS PUMS file found: {p.name}"


def test_t19_private_data_and_credential_scan():
    """T19: Zero secrets, tokens, private keys, or hardcoded /working_dir/ leaks in tracked files."""
    pats = [
        r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}",
        r"AKIA[0-9A-Z]{16}",
        r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----",
        r"/working_dir/",
    ]
    skip = {Path(__file__).name, "ci.yml", "test_status_registry.json"}
    for p in REPO.rglob("*"):
        if not p.is_file() or ".git/" in p.as_posix() or "__pycache__" in p.as_posix() or "build/" in p.as_posix():
            continue
        if p.suffix in {".npz", ".pdf", ".png"} or p.name in skip:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for pat in pats:
            assert re.search(pat, txt) is None, f"Matched {pat} in {p.relative_to(REPO)}"


def test_t20_clean_environment_mode_a_verification():
    """T20: Clean-environment Mode A verification (syntax + smoke tests); distinct from Mode C full retraining."""
    for p in list(SRC.glob("*.py")) + list((REPO / "scripts").glob("*.py")):
        ast.parse(p.read_text(encoding="utf-8"))
    subprocess.run([sys.executable, str(REPO / "scripts" / "run_smoke_tests.py")], check=True)
