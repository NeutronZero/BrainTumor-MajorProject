# Benchmarking Harness (`scripts/bench`)

## Overview
Benchmarking harness and execution scripts for system integration (SYSINT), measuring inference latency, cold load time, throughput, GPU memory allocation, and mixed precision (FP16/FP32/ONNX).

## Interface
- CLI benchmarking runners measuring classify, segment, consistency_k8, and analyze execution latency across devices.
- Profiles peak GPU memory allocation and cold load overhead.

## Invariants
- Benchmark runs require deterministic seed inputs with fixed repetition counts.
- Latency profiling must capture min, max, mean, median, and p95 distributions.
- Accuracy delta floors vs FP32 reference must satisfy Macro-F1/Dice >= -0.01.

## Side Effects
- Writes performance benchmark metrics to `outputs/SYSINT/`.

## Verification
- Run: `pytest tests/unit/test_amp.py`
