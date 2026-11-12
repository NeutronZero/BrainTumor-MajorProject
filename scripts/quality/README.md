# Quality Gate Batch Verification (`scripts/quality`)

## Overview
Input quality gate runner and batch verification scripts validating input MRI slices against clinical research workstation ingestion criteria (Q01–Q10).

## Interface
- Batch quality validation CLI runner evaluating images against Q01–Q10 checks.

## Invariants
- Failures must explicitly return all triggered quality rule codes (`Q01_undecodable` to `Q10_mime_mismatch`).
- Undecodable, undersized, or MIME-mismatched files are rejected prior to model inference.

## Side Effects
- Logs quality evaluation results and assessment verdicts.

## Verification
- Run: `pytest tests/unit/test_quality.py`
