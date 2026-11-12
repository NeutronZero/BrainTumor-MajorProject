# Post-Baseline Assessment (`scripts/pba`)

## Overview
Post-Baseline Assessment (PBA) suite evaluating model robustness under controlled input corruptions and domain shifts without modifying frozen checkpoints.

## Interface
- `python scripts/pba/pba003_robustness.py`: Evaluates CLS-001 and SEG-001 on predefined perturbations (Gaussian noise, JPEG, downscale, intensity shift).
- `common.load_frozen(root: Path)`: Loads frozen calibration, data manifest, and classifier model.
- `common.infer_split(root, clf, manifest, which, T, t1, t2, excl_test, tf)`: Deterministic per-case inference.

## Invariants
- Strictly descriptive: reports per-perturbation delta accuracy and delta Dice; no aggregate score computed.
- Pure evaluation: `torch.no_grad()` and `model.eval()` throughout; frozen checkpoints unchanged.
- Incremental resume: completed perturbations are skipped and never re-selected.

## Side Effects
- Writes perturbation evaluation metrics to `outputs/PBA-003/pba003.json`.

## Verification
- Run: `python scripts/pba/pba003_robustness.py`
