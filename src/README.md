# `src`

## Overview
Root source directory encompassing the entire `brain_tumor` engineering package and its domain subpackages.

## Subdirectories & Boundaries
- [brain_tumor](./brain_tumor/README.md): Core modular MRI analysis domain package, implementing classification, segmentation, post-hoc calibration, input quality gates, uncertainty quantification, explainability, and the shared inference service.

## Invariants
- Contains only library code; user-facing APIs (`app/`) and experiment scripts (`scripts/`) reside outside `src`.
- All subpackages adhere strictly to canonical contracts defined in `brain_tumor.contracts`.

## Verification
- Run: `pytest`
