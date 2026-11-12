# EGM Drift Report (2026-11-12)

Target: Elephant-and-Goldfish Model (EGM) contracts and README blueprints across `BrainTumor-MajorProject`.

---

## README.md (Repository Root Blueprint)

No drift detected.

- All 4 major subtrees (`src/`, `app/`, `frontend/`, `scripts/`) map to verified existing child blueprints.
- System State precedence (`degraded > uncertain > tumor_unlocalized > tumor_localized > healthy`) and derived `tumor_detected` invariant match `src/brain_tumor/contracts.py`.
- Verification commands (`python scripts/reproducibility_check.py`, `python -m pytest -q`, `python scripts/release/verify_manifest.py`) match active scripts and pyproject configuration.

---

## src/brain_tumor/README.md

No drift detected.

- Pydantic models (`BrainTumorResult`, `ClassificationResult`, `LocalizationResult`) and helper functions (`derive_system_state`, `sha256_file`, `load_config_with_hash`, `get_project_root`) match definitions in `contracts.py`, `config.py`, and `registry.py`.
- Subdirectory links resolve to all 12 existing domain packages.

---

## src/brain_tumor/classification/README.md

No drift detected.

- Public functions (`build_classifier`, `state_for_ckpt`, `fit_temperature`, `ece`, `select_taus`, `np_arange`) match definitions in `models.py` and `calibrate.py`.
- Invariants (validation-only calibration, DataParallel prefix stripping) match code implementation.

---

## src/brain_tumor/data/README.md

No drift detected.

- Dataset classes (`load_manifest`, `ClsDataset`, `SegDataset`) and holdout guard methods (`LockedHoldoutGuard.install`, `authorized_access`, `is_locked_test_path`) match `brisc.py` and `locked_holdout.py`.
- Fail-closed validation rules match `load_manifest`.

---

## src/brain_tumor/explain/README.md

No drift detected.

- Functions (`resolve_target_layer`, `gradcam_heatmap`, `upsample_cam`, `jet`, `overlay`, `cam_mass_in_bbox`, `build_report`) match `gradcam.py` and `report.py`.
- Backbone targeting priority and hook cleanup guarantees match code implementation.

---

## src/brain_tumor/inference/README.md

No drift detected.

- `InferenceService` methods (`classify`, `segment`, `localize`, `consistency`, `quality`, `reliability`, `explain`, `analyze`, `analyze_batch`) match `service.py`.
- Fixed consistency seeds ($7003 + k$), `weights_only=True` loading, and FP16 autocast match implementation.

---

## src/brain_tumor/localization/README.md

No drift detected.

- `extract` signature and return tuple match `localization/extract.py`.
- Frozen `largest_plus_total` component policy (threshold 0.5, min area 10px) matches code.

---

## src/brain_tumor/models/README.md

No drift detected.

- Factory functions (`get_model_builder`, `build_convnextv2_tiny`, `build_densenet121`, `build_deeplabv3plus`, `build_unetplusplus`) and classes (`ConvNeXtV2Tiny`, `DenseNet121Classifier`, `DeepLabV3Plus`, `UNetPlusPlus`) match `src/brain_tumor/models/`.

---

## src/brain_tumor/quality/README.md

No drift detected.

- `assess` function and constants (`MIN_SIDE_PX`, `MAX_ASPECT`, `MIN_STD`, `MIN_RANGE`, `MIN_MEAN`, `MAX_MEAN`, `MIN_FOREGROUND_FRAC`, `MAX_BYTES`, `_MAX_PIXELS`) match `quality/gate.py`.

---

## src/brain_tumor/reliability/README.md

No drift detected.

- `reliability_report` function and stability criteria (confident classification, 1.0 consistency, quality accept, localized segmentation) match `reliability/engine.py`.

---

## src/brain_tumor/segmentation/README.md

No drift detected.

- `DoubleConv`, `UNet`, and `dice_bce_loss` match `segmentation/unet.py`.

---

## src/brain_tumor/utils/README.md

No drift detected.

- Deterministic seeding (`set_global_seed`, `worker_init_fn`, `make_generator`), AMP helpers (`autocast_if_cuda`, `make_grad_scaler`, `inference_no_grad`), and GPU capability gate (`require_cuda_arch`) match `utils/`.

---

## app/api/README.md & app/api/routers/README.md

No drift detected.

- FastAPI application instance, health check (`GET /health`), Prometheus metrics (`GET /metrics`), and modular endpoints (`/classify`, `/analyze`, `/analyze_batch`, `/segment`, `/localize`, `/quality`, `/consistency`, `/reliability`, `/explain`) match `app/api/main.py` and `app/api/routers/`.
- Middleware chain and pre-parse body capping limits match implementation.

---

## app/streamlit/README.md

No drift detected.

- Direct-call in-process execution, payload building (`build_payload`), rendering functions, and `@st.cache_resource` match `app/streamlit/app.py`.

---

## frontend/README.md, frontend/src/README.md & frontend/src/components/README.md

No drift detected.

- React components (`AnalysisView`, `ExplainViewer`, `SystemStateBadge`, `ObserverTile`, `DisclaimerBanner`), API client functions (`checkHealth`, `analyzeImage`, `explainImage`), and TypeScript data models match `frontend/src/`.
- Scripts and verification commands match `frontend/package.json`.

---

## scripts/README.md & Subdirectories

No drift detected.

- Subsystem scripts across all 15 operational directories (`bench`, `benchmark`, `data_gate`, `demo`, `evaluate`, `explain`, `final`, `off`, `pba`, `quality`, `release`, `reliability`, `train`, `unc`, `vv`) match existing filesystem scripts and entrypoints.
