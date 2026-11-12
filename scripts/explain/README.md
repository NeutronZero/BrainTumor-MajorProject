# Explainability Validation Scripts (`scripts/explain`)

## Overview
Explainability validation scripts and CLI tools for generating and evaluating Grad-CAM saliency heatmaps, bounding box mass fraction metrics, and multi-observer visual explanations.

## Interface
- CLI runner generating Grad-CAM visual attributions for input MRI slices.
- Attribution evaluation utilities measuring CAM mass distribution inside localized bounding boxes.

## Invariants
- Backbone targeting: prioritizes `features.7.2.block.0` on ConvNeXt-Tiny with automatic fallback to last `Conv2d`.
- Attribution normalization: heatmaps normalized to [0, 255] uint8 and bounding box mass bounded in [0.0, 1.0].

## Side Effects
- Generates attribution heatmap overlays and explanation metrics JSON records.

## Verification
- Run: `pytest tests/integration/test_explain.py tests/unit/test_explain_units.py`
