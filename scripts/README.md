# Operational & Evaluation Scripts (`scripts`)

## Overview
Central operational, utility, and evaluation scripting directory for the BrainTumor-MajorProject research prototype. Houses one-command application runners, artifact management tools, reproducibility checks, candidate model training and evaluation harnesses, and specialized subsystem evaluation suites.

## Subdirectories & Boundaries
- [bench](./bench/README.md): System integration latency, throughput, and hardware acceleration profiling.
- [benchmark](./benchmark/README.md): Extended performance benchmarking workspace (gitignored).
- [data_gate](./data_gate/README.md): Data Gate 0 dataset integrity audits and cross-split duplicate checks.
- [demo](./demo/README.md): Interactive demonstration and presentation utilities.
- [evaluate](./evaluate/README.md): Resampling statistics and bootstrap confidence interval computation.
- [explain](./explain/README.md): Grad-CAM visual explanation and saliency map validation.
- [final](./final/README.md): Release freeze verification and final milestone packaging.
- [off](./off/README.md): Offline inference and air-gapped execution verification.
- [pba](./pba/README.md): Post-Baseline Assessment robustness stress-testing (PBA-003).
- [quality](./quality/README.md): Input quality gate verification and ingestion checks (Q01–Q10).
- [release](./release/README.md): Release manifest construction (`build_manifest.py`) and verification (`verify_manifest.py`).
- [reliability](./reliability/README.md): Multi-observer consensus and system state synthesis verification.
- [train](./train/README.md): Candidate model training loops and experiment contract execution.
- [unc](./unc/README.md): Uncertainty quantification and discordance evaluation (UNC-001).
- [vv](./vv/README.md): Verification & validation compliance harness.

## Root Interface
- `python scripts/launch.py [api|ui|check]`: Unified runner for FastAPI, Streamlit UI, or smoke check.
- `python scripts/fetch_models.py [--check-only] [--repo REPO] [--only ...]`: Download and verify pinned checkpoints.
- `python scripts/reproducibility_check.py`: Golden-output smoke test (<30s) asserting deterministic inference.
- `python scripts/train_candidate.py --contract ...`: Candidate model training loop with contract validation.
- `python scripts/evaluate_candidate.py --contract ... --checkpoint ...`: Unified candidate evaluation pipeline.
- `python scripts/extract_figshare.py`: Figshare MATLAB .mat to PNG extraction utility.

## Invariants
- Research prototype framing: strictly not for clinical diagnostic decisions.
- Locked holdout protection: locked test partitions are protected by `LockedHoldoutGuard`.
- Checkpoints verified against SHA256 hashes in `docs/release_manifest.md` before use.

## Side Effects
- Spawns local HTTP/UI servers on ports 8000/8501.
- Downloads checkpoint weights from Hugging Face Hub to `checkpoints/`.
- Generates evidence JSON and manifest documentation.

## Verification
- Run: `python scripts/launch.py check`
- Run: `pytest -q`
