# API Contract Reference — ENG-002 & Modular Router Architecture (descriptive; semantics frozen)

Base: shared `InferenceService`. Envelopes: 415 unsupported_type,
413 file_too_large (>10MB single, >32MB aggregate), 422 undecodable_image, 500 inference_failed
(type name only, never traces), 504 inference_timeout, 503 inference_busy. All single-image uploads: multipart `file`.

## Architecture & Modular Routers

The API (`app/api/`) is partitioned into focused routers with centralized dependencies:
- `routers/classification.py`: `/classify`, `/analyze`, `/analyze_batch`
- `routers/segmentation.py`: `/segment`, `/localize`
- `routers/analysis.py`: `/quality`, `/consistency`, `/reliability`, `/explain`
- `main.py`: `/health`, `/metrics`, and global middleware pipeline
- `dependencies.py`: Shared dependencies, bounded file readers, input decoders, and service accessor (`get_service()`).

## Middleware Pipeline (Execution Order)

1. **`SecurityHeadersMiddleware`** (outermost): Injects security headers across all responses (including 401/429/500/504): `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Strict-Transport-Security`, `Content-Security-Policy: default-src 'none'`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`.
2. **`RequestIDMiddleware`**: Capped client request ID propagation (`X-Request-ID`) and middleware-level Prometheus terminal status accounting.
3. **`AuthRateLimitMiddleware`**: Bearer token authentication (`BT_API_TOKEN`) and per-client fixed-window rate limiter (`BT_RATE_LIMIT`, default 120/min). Proxy IP resolved via `BT_TRUST_PROXY`.
4. **`InferenceTimeoutMiddleware`**: Request execution timeout (`BT_INFERENCE_TIMEOUT`, default 120s) and concurrency limiting semaphore (`BT_MAX_CONCURRENT_INFERENCE`, default 64).
5. **`ContentLengthGuardMiddleware`**: Pre-parse `Content-Length` validation rejecting oversized bodies before Starlette parses multipart payloads into memory.

## Endpoints

### GET /health

Returns system liveness, loaded model status, frozen calibration parameters, and TTL-cached artifact integrity report:
`{status: ok|degraded, models: {classifier, segmenter}, calibration: {T, tau1, tau2} | "unavailable", version, integrity: {artifacts, all_present}, disclaimer}`.

### GET /metrics

Exposes Prometheus metrics in standard exposition format:
- `inference_requests_total`: Counter by endpoint and HTTP status.
- `inference_latency_seconds`: Histogram of model inference execution latency by stage.
- `http_request_latency_seconds`: Histogram of total HTTP round-trip latency by endpoint.

### POST /classify

Body: single image multipart `file`. Returns `{predicted_class, probabilities{4}, confidence,
classification_state, disclaimer}`. Frozen T/taus.

### POST /segment

Body: single image multipart `file`. Returns `{segmentation_state: empty|nonempty|unavailable,
localization{bbox|centroid|area_pixels}, warnings[], disclaimer}`. Threshold 0.5.

### POST /localize

Body: single image multipart `file`. Returns `LocalizationResult` (bbox xyxy original px, centroid, area_pixels, disclaimer).

### POST /quality

Body: raw bytes multipart `file`. Returns `{verdict: accept|reject, failed: [Q01..Q09], facts, disclaimer}`.
Descriptive; never blocks inference.

### POST /consistency

Body: single image multipart `file`. Returns `{k: 8, sigma: 0.05, clean_pred, agreement_fraction,
flagged, disclaimer}`. Descriptive; never alters state.

### POST /analyze[?consistency_probes=true]

Body: single image multipart `file`. Returns the canonical BrainTumorResult fields plus
`quality`, `consistency` (unless disabled), `reliability`. tumor_detected
is derived (predicted_class != notumor), never supplied.

### POST /analyze_batch[?consistency_probes=true]

Body: multipart `files` list. Evaluates a batch of MRI slices under strict aggregate safety bounds:
- Max 16 files per request.
- Max 32 MB aggregate declared body bytes.
- Max 64 MP aggregate decoded pixels.
Returns array of `AnalyzePayload` results.

### POST /reliability

Body: single image multipart `file`. Returns the REL-001 structured report (classification, consistency,
quality, segmentation, localization, reliability stable/review + basis, clinical_meaning false). Descriptive.

### POST /explain

Body: single image multipart `file`. Returns analyze fields + consistency + quality +
gradcam{target_layer, heatmap/overlay PNG b64, stats} +
segmentation_vis{mask/overlay b64, focus_in_bbox} + report_text +
disclaimer. Inference outputs bit-identical to /analyze.
