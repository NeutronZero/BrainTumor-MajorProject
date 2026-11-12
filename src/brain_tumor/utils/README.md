# Core Utilities (`src/brain_tumor/utils`)

## Overview
Deterministic random seed controllers, version-aware AMP context managers, training execution loop, and CUDA architecture verification.

## Interface
- `set_global_seed(seed: int) -> None`
- `worker_init_fn(worker_id: int, base_seed: int = 42) -> None`
- `make_generator(base_seed: int = 42) -> torch.Generator | None`
- `autocast_if_cuda(enabled: bool = True) -> ContextManager`
- `make_grad_scaler(enabled: bool = True) -> GradScaler | None`
- `require_cuda_arch(min_major: int = 7, min_minor: int = 0) -> str`
- `inference_no_grad() -> ContextManager`
- `fit(...) -> dict`

## Invariants
- `set_global_seed` sets Python, NumPy, PyTorch CPU/CUDA RNGs and locks CuDNN deterministic=True.
- `worker_init_fn` derives deterministic worker seed as base_seed + worker_id.
- AMP routines safely return nullcontext/None on CPU to guarantee CI safety.
- `require_cuda_arch` verifies GPU capability >= sm_70 on CUDA devices.

## Side Effects
- Mutates global RNG states across Python, NumPy, and PyTorch.

## Verification
- Run: `pytest tests/unit/test_amp.py tests/regression/test_seed_config_registry.py`
