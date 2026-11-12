# Candidate Model Training Loop (`scripts/train`)

## Overview
Model training orchestration and experiment execution harness for candidate architectures, baseline models, and ablation studies.

## Interface
- Training loops accepting experiment contract YAML specifications and compute budget arguments.

## Invariants
- Maximization metrics (`mean_dice`) must initialize tracking floor to 0.0 to prevent checkpoint dropping.
- Respects `LockedHoldoutGuard`: development training runs cannot access locked test partitions.
- Omitted from default test coverage threshold per `pyproject.toml`.

## Side Effects
- Saves model checkpoints (`best.pt`, `last.pt`) and training metrics logs to experiment output directories.

## Verification
- Run: `pytest tests/unit/test_train_candidate_tracking.py`
