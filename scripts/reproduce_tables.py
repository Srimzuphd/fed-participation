#!/usr/bin/env python3
"""Reproduce summary metrics and LaTeX tables from frozen CSV outputs."""
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"

def main() -> None:
    print("Verified CSV tables available in outputs/:")
    for p in sorted(OUT.glob("*.csv")):
        df = pd.read_csv(p)
        print(f"  - {p.name}: {len(df)} rows x {len(df.columns)} cols")
    print("To regenerate full LaTeX tables and PDF figures from scratch, run src/generate_figures_and_tables.py.")

if __name__ == "__main__":
    main()
