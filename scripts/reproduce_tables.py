#!/usr/bin/env python3
"""Regenerate manuscript LaTeX tables directly from frozen CSV outputs (no model retraining)."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate publication LaTeX tables from frozen outputs/*.csv")
    parser.add_argument("--out-dir", type=Path, default=REPO / "build", help="Base output directory")
    args = parser.parse_args()

    fig_dir = args.out_dir / "figures"
    tab_dir = args.out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["FED_PARTICIPATION_ROOT"] = str(REPO)
    env["FED_PARTICIPATION_OUT_DIR"] = str(REPO / "outputs")
    env["FED_PARTICIPATION_G5_DIR"] = str(REPO / "outputs")
    env["FED_PARTICIPATION_CONFIG_DIR"] = str(REPO / "configs")
    env["FED_PARTICIPATION_FIG_DIR"] = str(fig_dir)
    env["FED_PARTICIPATION_TAB_DIR"] = str(tab_dir)

    subprocess.run([sys.executable, str(REPO / "src" / "generate_figures_and_tables.py")], env=env, check=True)
    tables = sorted(tab_dir.glob("*.tex"))
    assert len(tables) >= 8, f"Expected >=8 generated LaTeX tables, got {len(tables)}"
    print(f"Regenerated {len(tables)} LaTeX tables in {tab_dir}")


if __name__ == "__main__":
    main()
