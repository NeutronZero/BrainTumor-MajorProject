# Uncertainty Quantification Harness (`scripts/unc`)

## Overview
Uncertainty quantification harness and analysis utilities (UNC-001) evaluating multi-observer agreement, discordance detection, and confidence calibration under domain shift.

## Interface
- Uncertainty characterization runners computing prediction entropy and test-time perturbation agreement.

## Invariants
- Monitors discordance between classification confidence and segmentation localization.
- Operates under read-only evaluation semantics with frozen temperature scaling parameters.

## Side Effects
- Writes uncertainty distributions and multi-observer agreement metrics to `outputs/UNC-001/unc001.json`.

## Verification
- Run: `pytest tests/unit/test_contracts.py`
