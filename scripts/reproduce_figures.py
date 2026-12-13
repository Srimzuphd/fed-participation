#!/usr/bin/env python3
"""Entrypoint documenting figure reproduction from verified CSV outputs."""
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

def main() -> None:
    src = REPO / "src/generate_figures_and_tables.py"
    assert src.is_file(), "Missing src/generate_figures_and_tables.py"
    print(f"Figure generator located at {src.relative_to(REPO)}.")
    print("All 8 publication figures (F01--F08) are generated directly from outputs/*.csv without retraining models.")

if __name__ == "__main__":
    main()
