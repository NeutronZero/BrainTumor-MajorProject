# `app/api/routers`

## Overview
Modular FastAPI router package defining specialized HTTP endpoints for tumor classification, segmentation, localization, input quality assessment, perturbation consistency, reliability scoring, and Grad-CAM explainability.

## Interface
- **Classification Endpoints** (`routers/classification.py`):
  - `POST /classify` (file: `UploadFile`) -> `ClassifyPayload`
  - `POST /analyze` (file: `UploadFile`, `consistency_probes: bool = True`) -> `AnalyzePayload`
  - `POST /analyze_batch` (files: `list[UploadFile]`, `consistency_probes: bool = True`) -> `list[AnalyzePayload]`
- **Segmentation Endpoints** (`routers/segmentation.py`):
  - `POST /segment` (file: `UploadFile`) -> `SegmentPayload`
  - `POST /localize` (file: `UploadFile`) -> `LocalizePayload`
- **Analysis & Explainability Endpoints** (`routers/analysis.py`):
  - `POST /quality` (file: `UploadFile`) -> `QualityPayload`
  - `POST /consistency` (file: `UploadFile`) -> `ConsistencyPayload`
  - `POST /reliability` (file: `UploadFile`) -> `ReliabilityPayload`
  - `POST /explain` (file: `UploadFile`) -> `ExplainPayload`

## Invariants
- All success payloads embed `disclaimer: str` citing research-only, non-diagnostic prototype status.
- Upload validation enforces 10MB per-file bounds (`_read_bounded`), MIME sniffing (`filetype.guess`), and PIL decompression bomb caps.
- Batch requests strictly cap aggregate bounds: max 8 files, 32MB aggregate bytes, and 64M decoded pixels.
- Machine-readable error envelopes (413, 415, 422, 500) conceal internal paths and stack traces.
- Observers (Q01-Q09 quality, UNC-001 consistency) remain strictly descriptive and do not alter `system_state`.

## Side Effects
- Executes inference and explanation graph computations on the singleton `InferenceService`.
- Emits structured error logs with contextual `request_id` values on failure.

## Verification
```bash
pytest tests
python -m uvicorn main:app --app-dir app/api --host 127.0.0.1 --port 8000
```
