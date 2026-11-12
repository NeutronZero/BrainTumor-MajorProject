# `app`

## Overview
The `app` directory serves as the presentation and interface layer for BrainTumor-MajorProject. It exposes the modular inference engine (`src/brain_tumor/inference/service.py`) via two distinct application surfaces: an offline-first REST API and an interactive exploratory web console.

## Subdirectories & Boundaries
- [api](./api/README.md): Headless FastAPI service with production-grade middleware (bearer auth, rate limiting, security headers, timeout shedding, body caps). Exposes `/classify`, `/segment`, `/localize`, `/quality`, `/consistency`, `/reliability`, `/explain`, `/health`, and `/metrics`.
- [streamlit](./streamlit/README.md): Interactive graphical explorer providing direct in-process inference without network overhead. Renders verdict-first diagnostic cards, observer metric tiles, and Grad-CAM/segmentation visual overlays.

## Architecture Boundary
Both sub-applications are thin, stateless clients of `InferenceService`. Neither package modifies core models, contracts, or calibration parameters. All inputs undergo strict upload sanitization, and all outputs carry mandatory research-prototype disclaimers.

## Verification
```bash
python scripts/launch.py check
python scripts/launch.py api
python scripts/launch.py ui
pytest tests
```
