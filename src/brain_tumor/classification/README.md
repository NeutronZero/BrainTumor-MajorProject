# Classification Backbone & Calibration (`src/brain_tumor/classification`)

## Overview
Model backbone factory and post-hoc probability calibration (temperature scaling and dual-threshold selection) for brain tumor MRI classification.

## Interface
- `build_classifier(name: str, n_classes: int = 4, pretrained: bool = False) -> nn.Module`
- `state_for_ckpt(model: nn.Module) -> dict`
- `fit_temperature(logits: torch.Tensor, labels: torch.Tensor, init: float = 1.0) -> float`
- `ece(probs: torch.Tensor, labels: torch.Tensor, bins: int = 15) -> float`
- `select_taus(probs: torch.Tensor, labels: torch.Tensor) -> dict`
- `np_arange(a: float, b: float, s: float) -> list[float]`

## Invariants
- `fit_temperature` is strictly validation-only; fails safe to T=1.0 on optimization anomalies or implausible T outside (0.05, 20.0).
- `select_taus` optimizes val_macro_f1 - 0.5 * uncertain_rate over tau1 in [0.50, 0.95] and tau2 in [0.05, 0.40] before locking.
- `build_classifier` restricts architectures to convnext_tiny, densenet121, efficientnet_b0, resnet50 and replaces linear head for n_classes.
- `state_for_ckpt` strips DataParallel '.module' prefix before persistence.

## Side Effects
- Allocates PyTorch tensors and model parameters in memory.
- Executes L-BFGS optimization on CPU/CUDA during calibration fitting.

## Verification
- Run: `pytest tests/unit/test_models.py tests/unit/test_calibrate.py`
