# Shared Inference Service (`src/brain_tumor/inference`)

## Overview
Production `InferenceService` orchestrating classifier, segmenter, calibration, quality checks, consistency probes, and canonical contract validation. Directly shared by FastAPI and Streamlit.

## Interface
- `InferenceService(classifier_ckpt: Path | None = None, segmenter_ckpt: Path | None = None, device: str = 'cpu', project_root: Path | None = None)`
- `InferenceService.from_registry(project_root: Path | None = None) -> InferenceService`
- `InferenceService.classify(image: Any) -> dict`
- `InferenceService.segment(image: Any = None) -> dict`
- `InferenceService.localize(image: Any = None) -> LocalizationResult`
- `InferenceService.consistency(image: Any = None, k: int = 8, clean_pred: str | None = None) -> dict`
- `InferenceService.quality(data: bytes) -> dict`
- `InferenceService.reliability(image: Any = None, raw: bytes | None = None, ...) -> dict`
- `InferenceService.explain(image: Any = None, raw: bytes | None = None, ...) -> dict`
- `InferenceService.analyze(image: Any = None, consistency_probes: bool = True) -> BrainTumorResult`
- `InferenceService.analyze_batch(images: list[Any]) -> list[BrainTumorResult]`
- `get_request_id() -> str | None`
- `set_request_id(req_id: str | None = None) -> str`

## Invariants
- Strictly offline-first: zero remote network calls permitted.
- Loads checkpoints with `weights_only=True`; degrades gracefully if checkpoint is a Git LFS text pointer.
- Validates calibration integrity (finite T > 0, taus in [0, 1]).
- Consistency perturbations evaluate with fixed deterministic seeds (7003 + k).
- Inference outputs strictly conform to `BrainTumorResult` Pydantic contract.

## Side Effects
- Loads PyTorch model weights to CPU or CUDA device.
- Applies FP16 autocast during CUDA forward execution.
- Emits JSON stage latency logs with request ID tracking.

## Verification
- Run: `pytest tests/integration/test_system.py`
