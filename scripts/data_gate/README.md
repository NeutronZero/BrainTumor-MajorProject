# Data Gate 0 Integrity Audit (`scripts/data_gate`)

## Overview
Data Gate 0 orchestrator and automated integrity audit suite for the BRISC 2025 dataset enforcing fail-closed validation of source, hashes, characterization, duplicates, masks, and split overlap.

## Interface
- `python scripts/data_gate/run_gate.py`: Main orchestrator returning exit code 0 on PASS, 2 on FAIL.
- `audit_duplicates.main()`: Exact SHA256 duplicate detection across splits.
- `audit_near_duplicates.main()`: Perceptual hash near-duplicate audit (report-only policy).
- `audit_split_overlap.main()`: Patient ID / split isolation verification.
- `characterize_dataset.main()`: Dataset resolution, format, and class distribution profiling.
- `inspect_masks.main()`: Segmentation mask dimension, value range, and alignment audit.
- `verify_hashes.main()`: Cryptographic file integrity verification against source manifest.
- `verify_source.main()`: Upstream acquisition and source archive provenance checks.

## Invariants
- Fail-closed: failure in any hard check (`source`, `hashes`, `characterize`, `exact_duplicates`, `split_overlap`) exits with code 2.
- Read-only: never modifies, renames, or mutates source dataset files.
- Deterministic outputs: all generated reports use fixed keys, sorted JSON, and standard CSV format.

## Side Effects
- Writes `dataset_manifest.csv`, `dataset_summary.json`, `integrity_report.json`, `duplicate_report.json`, `near_duplicate_report.json`, `mask_report.json`, `split_overlap_report.json`, `gate_decision.json`, and `gate_report.md` to `outputs/data_gate_0/`.

## Verification
- Run: `pytest tests/data/test_gate_fail_open.py`
- Run: `python scripts/data_gate/run_gate.py`
