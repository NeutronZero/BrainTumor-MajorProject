# Reliability Engineering Suite (`scripts/reliability`)

## Overview
Reliability engineering harness and test observers evaluating multi-observer consensus, uncertainty propagation, and system state synthesis.

## Interface
- CLI runners evaluating multi-observer classification and segmentation consensus.
- Reliability verification harness testing system state synthesis under degraded and edge-case conditions.

## Invariants
- System state precedence: `degraded` > `uncertain` > `tumor_unlocalized` > `tumor_localized` > `healthy`.
- `tumor_detected` flag strictly equals `(predicted_class != 'notumor')`.

## Side Effects
- Logs reliability diagnostic reports and observer consensus matrices.

## Verification
- Run: `pytest tests/integration/test_reliability.py tests/unit/test_reliability_engine.py`
