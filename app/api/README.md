# `app/api`

## Overview
Hardened, offline-first FastAPI service providing HTTP access to the core `InferenceService`. Implements layered defenses including pre-parse body capping, bearer authentication, fixed-window rate limiting, timeout shedder, security headers, Prometheus metrics, and artifact integrity monitoring.

## Interface
- **Application Entrypoint**: `app/api/main.py` (`app = FastAPI(...)`)
- **Native Endpoints**:
  - `GET /health`: Model status (`loaded`/`unavailable`), calibration constants ($T, \tau_1, \tau_2$), and SHA-256 integrity report.
  - `GET /metrics`: Prometheus metric exposition (`inference_requests_total`, `inference_latency_seconds`, `http_request_latency_seconds`).
- **Service Accessor** (`app/api/dependencies.py`):
  - `get_service() -> InferenceService`: Module-global singleton accessor.
  - Shared gates: `_read_bounded`, `_decode`, `_image`, `_upload_size`.

## Invariants
- Mandatory token auth when `BT_ENV=production`.
- Fixed-window rate limiter keys on client IP (or `X-Forwarded-For` when `BT_TRUST_PROXY=true`).
- Pre-parse `ContentLengthGuardMiddleware` rejects bodies > 33MB before Starlette buffering.
- All responses include non-clinical `disclaimer` and security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `HSTS`, `CSP: default-src 'none'`).

## Side Effects
- Tracks Prometheus metrics and assigns/extracts `x-request-id` headers.
- Maintains in-memory rate-limiting timestamp windows under thread lock.
- Caches SHA-256 artifact verification results.

## Subdirectories & Boundaries
- [routers](./routers/README.md): Leaf endpoint packages (`classification`, `segmentation`, `analysis`). Boundary: Routers depend on `dependencies.py` and `brain_tumor.inference.service`; `main.py` aggregates routers.

## Verification
```bash
python scripts/launch.py api
pytest tests
```
