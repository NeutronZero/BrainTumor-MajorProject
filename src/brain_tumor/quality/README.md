# Input Quality Gate (`src/brain_tumor/quality`)

## Overview
Deterministic pre-inference image quality gate rejecting corrupted, blank, out-of-range, or extreme aspect ratio uploads.

## Interface
- `assess(data: bytes) -> dict`
- Constants:
  - `MIN_SIDE_PX: int = 64`
  - `MAX_ASPECT: float = 8.0`
  - `MIN_STD: float = 1.0`
  - `MIN_RANGE: float = 8.0`
  - `MIN_MEAN: float = 2.0`
  - `MAX_MEAN: float = 253.0`
  - `MIN_FOREGROUND_FRAC: float = 0.02`
  - `MAX_BYTES: int = 10485760`
  - `_MAX_PIXELS: int = 32000000`

## Invariants
- Zero-parameter heuristic checks: no learned models or test-tuned thresholds.
- Verdicts are strictly 'accept' if failed list is empty, else 'reject'.
- Rejection codes follow stable schema Q01..Q10 (including decompression bomb ceiling and MIME sniffing).
- Descriptive pre-check: never mutates input or overrides model predictions.

## Side Effects
- Decodes image bytes in-memory via PIL and NumPy.

## Verification
- Run: `pytest tests/unit/test_quality.py tests/data/test_gate_fail_open.py`
