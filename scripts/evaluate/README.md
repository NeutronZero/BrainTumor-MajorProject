# Statistical Evaluation & Uncertainty Intervals (`scripts/evaluate`)

## Overview
Statistical evaluation suite producing headline uncertainty intervals, confidence calibration diagnostics, and resampling statistics for model performance validation.

## Interface
- `python scripts/evaluate/bootstrap_ci.py`: Computes Clopper-Pearson 95% binomial CI for accuracy and 10,000-replicate percentile bootstrap 95% CI for Macro-F1.
- `clopperPearson(k: int, n: int, alpha: float)`: Exact binomial confidence interval via Beta quantiles.
- `macroF1FromConfusion(cm: np.ndarray)`: Macro-F1 across canonical 4-class confusion matrix.

## Invariants
- Deterministic: fixed seed `RandomState(42)` reproducing headline interval [0.990400, 0.999101] exactly to 6 decimal places.
- Resampling-only: operates on frozen `per_case_test.json` without model execution or locked-test re-inference.

## Side Effects
- Reads `outputs/PBA-001/per_case_test.json`.
- Writes `outputs/PBA-001/bootstrap_ci.json`.

## Verification
- Run: `pytest tests/regression/test_bootstrap_ci.py`
