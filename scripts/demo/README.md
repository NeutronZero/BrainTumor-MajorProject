# Interactive Demonstration Harness (`scripts/demo`)

## Overview
Demonstration harness and presentation utilities supporting interactive research workstation validation, synthetic slice generation, and end-to-end interface smoke checks.

## Interface
- Interactive session runners for UI demonstration and workstation walkthroughs.
- Synthetic slice generators for presentation and smoke testing without raw patient data.

## Invariants
- Uses synthetic or public demo samples only; zero contact with locked test partitions.
- Enforces research software disclaimer on all presented outputs.

## Side Effects
- Emits synthetic sample images and demo session output files.

## Verification
- Run: `python scripts/launch.py check`
