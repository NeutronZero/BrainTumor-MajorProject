# U-Net Segmentation Baseline (`src/brain_tumor/segmentation`)

## Overview
Baseline 2D U-Net convolutional architecture for brain tumor segmentation and combined Dice-BCE loss function.

## Interface
- `DoubleConv(cin: int, cout: int) -> nn.Module`
- `UNet(in_ch: int = 1, base: tuple[int, ...] = (64, 128, 256, 512)) -> nn.Module`
- `dice_bce_loss(logits: torch.Tensor, targets: torch.Tensor, dice_w: float = 1.0, bce_w: float = 1.0, smooth: float = 1e-6) -> torch.Tensor`

## Invariants
- Takes 1-channel grayscale input and produces 1-channel raw unthresholded logits.
- Skip connection dimension mismatches are resolved via bilinear interpolation.
- `dice_bce_loss` computes per-sample Dice and BCE before returning reduction mean.

## Side Effects
- Allocates neural network parameters and activations in PyTorch.

## Verification
- Run: `pytest tests/unit/test_models.py`
