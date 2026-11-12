# Localization Extraction (`src/brain_tumor/localization`)

## Overview
Post-processing component extractor deriving original-pixel bounding boxes, centroids, and area statistics from segmentation probability maps.

## Interface
- `extract(prob_map: np.ndarray, orig_hw: tuple[int, int], threshold: float = 0.5, min_area: int = 10) -> tuple[LocalizationResult, list[str]]`

## Invariants
- Threshold fixed at 0.5 with minimum component area of 10 pixels.
- Component policy 'largest_plus_total': bbox and centroid derived from largest connected component; area_pixels is sum of all components >= 10 px.
- Emits 'multiple_components' warning if more than one qualifying component exists.
- Reserved code 'oversized_component_filtered' is intentionally never emitted to preserve frozen localization semantics.

## Side Effects
- None (pure NumPy/SciPy in-memory computation).

## Verification
- Run: `pytest tests/unit/test_localization.py`
