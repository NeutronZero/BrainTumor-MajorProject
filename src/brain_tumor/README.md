# Brain Tumor Domain Package (`src/brain_tumor`)

## Overview
Domain package root containing frozen schemas (`contracts.py`), cryptographic hashed configuration loaders (`config.py`), and model registry (`registry.py`). Coordinates the core machine learning inference, explainability, and evaluation pipeline.

## Interface
- `BrainTumorResult` (Pydantic model)
- `ClassificationResult` (Pydantic model)
- `LocalizationResult` (Pydantic model)
- `derive_system_state(predicted_class, classification_state, segmentation_state, warnings) -> str`
- `CANONICAL_CLASSES`, `CLASS_TO_IDX`, `IDX_TO_CLASS`
- `LOCALIZATION_SCHEMA`
- `sha256_file(path: Path) -> str`
- `sha256_dict(obj: dict) -> str`
- `load_yaml(path: Path) -> dict`
- `load_config_with_hash(path: Path) -> tuple[dict, str]`
- `get_project_root(anchor: Path | None = None) -> Path`
- `ModelEntry`, `ModelRegistry`

## Subdirectories & Boundaries
- [classification](./classification/README.md): Backbone model factories and post-hoc probability calibration ($T, \tau_1, \tau_2$).
- [data](./data/README.md): BRISC dataset loaders and locked holdout access enforcement.
- [explain](./explain/README.md): Grad-CAM saliency extraction and diagnostic report generation.
- [inference](./inference/README.md): Central shared `InferenceService` for FastAPI and Streamlit.
- [localization](./localization/README.md): Connected component extraction and bounding-box derivation.
- [models](./models/README.md): Candidate architectures (ConvNeXt-V2, DenseNet-121, DeepLabV3+, UNet++).
- [optimization](./optimization/README.md): Reserved package for model acceleration and quantization.
- [preprocessing](./preprocessing/README.md): Deterministic evaluation and geometry-synced augmentations.
- [quality](./quality/README.md): Input quality gate (Q01–Q10) rejecting corrupted or anomalous scans.
- [reliability](./reliability/README.md): REL-001 multi-observer stability report synthesis.
- [segmentation](./segmentation/README.md): U-Net convolutional baseline and Dice-BCE loss.
- [utils](./utils/README.md): Deterministic seeding, AMP helpers, and CUDA capability checks.

## Invariants
- Canonical vocabulary locked to: `glioma`, `meningioma`, `pituitary`, `notumor`.
- SystemState precedence strictly enforced: `degraded` > `uncertain` > `tumor_unlocalized` > `tumor_localized` > `healthy`.
- `tumor_detected` is derived (`predicted_class != "notumor"`), never supplied.
- Localization coordinates must be non-negative xyxy ints in original input pixels.
- `ModelRegistry` strictly registers only `best.pt` checkpoint files.

## Side Effects
- Reads YAML and checkpoint files from disk; computes cryptographic SHA256 digests.

## Verification
- Run: `pytest tests/unit/test_contracts.py tests/unit/test_contracts_property.py`
