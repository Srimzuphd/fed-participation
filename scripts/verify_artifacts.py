#!/usr/bin/env python3
"""Verify repository SHA-256 integrity and untouched frozen scientific artifact hashes."""
from pathlib import Path
import hashlib
import sys

REPO = Path(__file__).resolve().parent.parent


def verify_manifest(manifest_path: Path, label: str) -> int:
    assert manifest_path.is_file(), f"Missing manifest: {manifest_path.name}"
    lines = [ln.strip() for ln in manifest_path.read_text().splitlines() if ln.strip()]
    failures = []
    for ln in lines:
        expected_hash, rel_path = ln.split("  ", 1)
        fp = REPO / rel_path
        if not fp.is_file():
            failures.append(f"MISSING: {rel_path}")
            continue
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual != expected_hash:
            failures.append(f"HASH MISMATCH: {rel_path}")
    if failures:
        print(f"{label} FAILED ({len(failures)} issues):")
        for f in failures:
            print(" ", f)
        sys.exit(1)
    print(f"Verified {len(lines)}/{len(lines)} {label} SHA256 checksums OK.")
    return len(lines)


def main() -> None:
    verify_manifest(REPO / "SHA256SUMS_FROZEN_ARTIFACTS.txt", "frozen scientific artifact")
    verify_manifest(REPO / "SHA256SUMS.txt", "repository")
    n_src = len(list((REPO / "src").glob("*.py")))
    n_ckpt = len(list((REPO / "checkpoints").glob("*.npz")))
    n_csv = len(list((REPO / "outputs").glob("*.csv")))
    assert n_src == 5 and n_ckpt == 3 and n_csv == 17, f"Unexpected counts: {n_src}/{n_ckpt}/{n_csv}"
    print(f"Artifact verification PASSED: {n_src} scripts, {n_ckpt} checkpoints, {n_csv} CSV outputs.")


if __name__ == "__main__":
    main()
