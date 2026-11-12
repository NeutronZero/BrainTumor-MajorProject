# Dataset Ingestion & Locked Holdout Guard (`src/brain_tumor/data`)

## Overview
Dataset manifest ingestion, PyTorch Dataset adapters (`ClsDataset`, `SegDataset`), and locked holdout test-set access enforcement guard.

## Interface
- `load_manifest(manifest_csv: Path) -> list[dict]`
- `ClsDataset(project_root: Path, manifest_rows: list[dict], split: str, transform=None)`
- `SegDataset(project_root: Path, manifest_rows: list[dict], split: str, transform=None)`
- `LockedHoldoutGuard.install() -> None`
- `LockedHoldoutGuard.authorized_access(reason: str)`
- `LockedHoldoutGuard.is_locked_test_path(path: Path) -> bool`

## Invariants
- `load_manifest` fails closed on missing required columns, empty entries, or unseen class labels.
- Path separators normalized from Windows backslashes to POSIX slashes.
- `LockedHoldoutGuard` intercepts all filesystem access to `data/brisc2025/classification_task/test/` and raises PermissionError without explicit authorized context.

## Side Effects
- Reads manifest CSV and MRI image files from disk.
- Modifies thread-local guard state for authorized test evaluation.

## Verification
- Run: `pytest tests/unit/test_datasets.py tests/test_locked_holdout.py`
