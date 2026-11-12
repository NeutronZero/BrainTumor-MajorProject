# Reliability Synthesis (`src/brain_tumor/reliability`)

## Overview
REL-001 multi-observer evidence fusion synthesizing classification, consistency, quality, and segmentation into stability reports.

## Interface
- `reliability_report(classification: dict, consistency: dict, quality: dict | None, segmentation_state: str, localization: dict, system_state: str) -> dict`

## Invariants
- Summary is 'stable' iff classification is confident, consistency agreement is 1.0, quality is accept, and tumor localization is coherent.
- Otherwise summary is 'review' with explicit reason strings in basis.
- Field 'clinical_meaning' is always hardcoded to False.
- Descriptive observer: does not alter system_state or model predictions.

## Side Effects
- None (pure functional dictionary generation).

## Verification
- Run: `pytest tests/unit/test_reliability_engine.py tests/integration/test_reliability.py`
