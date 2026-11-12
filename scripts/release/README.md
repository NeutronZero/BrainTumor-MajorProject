# Release Engineering Toolchain (`scripts/release`)

## Overview
Release engineering and artifact provenance toolchain for generating and validating cryptographic manifests of all release-critical files.

## Interface
- `python scripts/release/build_manifest.py`: Computes SHA256 hashes and file sizes, regenerating `docs/release_manifest.md`.
- `python scripts/release/verify_manifest.py [--root DIR]`: Validates current working tree or release archive against `docs/release_manifest.md`.

## Invariants
- Fail-closed: exits code 1 immediately on any missing file, size mismatch, or checksum discrepancy.
- Manifest generation is purely deterministic file hashing with zero test partition contact.

## Side Effects
- `build_manifest.py` overwrites `docs/release_manifest.md`.
- `verify_manifest.py` prints verification results to stdout.

## Verification
- Run: `python scripts/release/verify_manifest.py`
