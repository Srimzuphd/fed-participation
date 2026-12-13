#!/usr/bin/env python3
"""Verify repository structure, checkpoint readability, CSV integrity, and SHA256SUMS.txt."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent

REQUIRED_SCRIPTS = [
    "src/run_g4_confirmatory_real.py",
    "src/run_g4_stress_and_tests.py",
    "src/run_g5_audits_and_oracle.py",
    "src/generate_figures_and_tables.py",
    "src/run_g5_tests_t01_t41.py",
]
REQUIRED_CHECKPOINTS = [
    "checkpoints/D1_ACSIncome_g4_models.npz",
    "checkpoints/D2_ACSEmployment_g4_models.npz",
    "checkpoints/D3_ACSPublicCoverage_g4_models.npz",
]

def main() -> None:
    for rel in REQUIRED_SCRIPTS + REQUIRED_CHECKPOINTS:
        p = REPO / rel
        assert p.is_file(), f"Missing required artifact: {rel}"

    # Verify checkpoints load cleanly
    for rel in REQUIRED_CHECKPOINTS:
        data = np.load(REPO / rel, allow_pickle=False)
        assert len(data.files) > 0, f"Empty checkpoint: {rel}"

    # Verify all 17 CSV outputs load cleanly and are non-empty
    csvs = sorted((REPO / "outputs").glob("*.csv"))
    assert len(csvs) == 17, f"Expected 17 CSV outputs, found {len(csvs)}"
    for c in csvs:
        df = pd.read_csv(c)
        assert len(df) > 0, f"Empty CSV output: {c.name}"

    # Verify SHA256SUMS.txt if present
    sha_file = REPO / "SHA256SUMS.txt"
    if sha_file.exists():
        lines = [ln.strip() for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for ln in lines:
            expected, relpath = ln.split(None, 1)
            target = REPO / relpath
            assert target.is_file(), f"Missing hashed file: {relpath}"
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            assert actual == expected, f"Checksum mismatch for {relpath}"
        print(f"Verified {len(lines)}/{len(lines)} SHA256 checksums OK.")

    print(f"Artifact verification PASSED: 5 scripts, 3 checkpoints, {len(csvs)} CSV outputs.")

if __name__ == "__main__":
    main()
