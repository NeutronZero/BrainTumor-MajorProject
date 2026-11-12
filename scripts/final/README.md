# Milestone Freeze & Audit Checks (`scripts/final`)

## Overview
Final milestone freeze verification and delivery packaging scripts, ensuring all release invariants and audit gates are met before tagging.

## Interface
- Release freeze audit and verification runners.
- Packaging scripts validating repository clean state against release tags.

## Invariants
- Release integrity: all release-critical files must match pinned SHA256 hashes in `docs/release_manifest.md`.
- Zero untracked code modifications permitted in frozen release baseline.

## Side Effects
- Emits release audit verification summaries to stdout.

## Verification
- Run: `python scripts/release/verify_manifest.py`
