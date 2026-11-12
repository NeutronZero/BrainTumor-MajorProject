# Preprocessing Pipelines (`src/brain_tumor/preprocessing`)

## Overview
Standardized preprocessing transformations for classification and geometry-synchronized segmentation image/mask pairs.

## Interface
- `build_cls_transform(train: bool, image_size: int = 224, hflip_p: float = 0.5, rot_deg: float = 10.0) -> transforms.Compose`
- `build_seg_pair_transform(train: bool, image_size: int = 256, mean: float = 0.0, std: float = 1.0, hflip_p: float = 0.5, rot_deg: float = 10.0, gauss_noise_sigma: float = 0.0) -> Callable`

## Invariants
- Evaluation transforms (`train=False`) are strictly deterministic.
- Classification pipeline converts inputs to 3-channel RGB and applies ImageNet mean/std normalization.
- Segmentation pair transform applies identical spatial rotations and flips to both image and mask; masks resized NEAREST and binarized > 127.
- Additive Gaussian noise (ROB-001) is photometric only, applied to image tensors during training without modifying masks.

## Side Effects
- Transforms PIL Images into PyTorch tensors.

## Verification
- Run: `pytest tests/unit/test_preprocessing.py`
