# Offline Verification Suite (`scripts/off`)

## Overview
Offline inference and air-gapped execution verification suite ensuring complete network detachment, local dependency isolation, and zero-telemetry operation.

## Interface
- Air-gapped verification runner testing `InferenceService`, FastAPI, and Streamlit offline readiness.

## Invariants
- Strictly zero outbound network calls during inference execution.
- Deterministic synthetic golden-output check completes in under 30 seconds.

## Side Effects
- Emits offline verification status logs to stdout.

## Verification
- Run: `python scripts/launch.py check`
