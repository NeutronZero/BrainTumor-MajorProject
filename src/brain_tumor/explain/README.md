# Explainability Observer (`src/brain_tumor/explain`)

## Overview
EXPL-001 explainability observer generating Grad-CAM heatmaps and structured diagnostic explanation reports with non-clinical disclaimers.

## Interface
- `resolve_target_layer(model: nn.Module) -> tuple[str, nn.Module]`
- `gradcam_heatmap(model: nn.Module, target: tuple[str, nn.Module], x: torch.Tensor, class_idx: int) -> tuple[np.ndarray, str]`
- `upsample_cam(cam: np.ndarray, size: tuple[int, int]) -> np.ndarray`
- `jet(m: np.ndarray) -> np.ndarray`
- `overlay(gray: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray`
- `cam_mass_in_bbox(cam: np.ndarray, bbox: tuple[int, int, int, int] | None) -> float | None`
- `build_report(payload: dict) -> dict`

## Invariants
- Strict observer: uses forward/backward hooks with guaranteed removal in finally blocks; zero model weight mutations.
- Target layer resolution priority: last Conv2d under 'features' (e.g. features.7.2.block.0 for ConvNeXt-Tiny), falling back to last Conv2d in model.
- All explanation reports append mandatory engineering disclaimer stating Grad-CAM visualizes contribution rather than validated clinical attention.

## Side Effects
- Attaches temporary hooks and executes backward pass (FP32) on classifier.
- Encodes PNG heatmap and overlay images to base64 strings.

## Verification
- Run: `pytest tests/unit/test_explain_units.py tests/integration/test_explain.py`
