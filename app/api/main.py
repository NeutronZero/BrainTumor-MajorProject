"""Thin FastAPI wrapper over the single InferenceService (§19). Offline-first.

Every success payload carries a `disclaimer` field: engineering prototype,
not a medical diagnosis. Error envelopes (415/413/422/500) are machine-readable
and carry no result payload.

Round-3 audit hardening: inference endpoints are gated by an optional
bearer token (env BT_API_TOKEN; unset = open prototype behavior) and a
fixed-window per-client rate limit (BT_RATE_LIMIT/min, default 120).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict
from starlette.middleware.base import BaseHTTPMiddleware

_log = logging.getLogger("brain_tumor.api")

INFERENCE_REQUESTS = Counter(
    "inference_requests_total", "Total inference requests", ["endpoint", "status"]
)
INFERENCE_LATENCY = Histogram(
    "inference_latency_seconds", "Inference latency in seconds", ["stage"]
)
REQUEST_LATENCY = Histogram(
    "http_request_latency_seconds", "HTTP request latency in seconds", ["endpoint"]
)


def _count_request(endpoint: str, status: int) -> None:
    INFERENCE_REQUESTS.labels(endpoint=endpoint, status=str(status)).inc()


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        _log.warning("invalid %s; using default %s", name, default)
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        _log.warning("invalid %s; using default %s", name, default)
        return default


_API_TOKEN = os.environ.get("BT_API_TOKEN") or None
_PRODUCTION = os.environ.get("BT_ENV", "").strip().lower() in {"production", "prod"}


def _require_auth() -> None:
    if _PRODUCTION and _API_TOKEN is None:
        raise RuntimeError("BT_API_TOKEN must be set in production mode.")


def _norm_path(path: str) -> str:
    """Normalize for inference-path checks (trailing-slash variants gate too)."""
    return path.rstrip("/") or "/"


def _safe_request_id(value: str) -> str:
    """Cap client-supplied request IDs (unbounded values bloat headers/logs)."""
    return value.strip()[:128]


_MAX_BODY_BYTES = 32 * 1024 * 1024 + 1024 * 1024  # batch cap + multipart overhead


def _body_too_large(headers: Any) -> bool:
    """True pre-parse Content-Length guard (Starlette parses before handlers)."""
    get = headers.get if hasattr(headers, "get") else (lambda k, d=None: None)
    try:
        declared = int(get("content-length") or 0)
    except (TypeError, ValueError):
        return False
    return declared > _MAX_BODY_BYTES


class _AuthError(Exception):
    def __init__(self, status: int, payload: dict):
        self.status = status
        self.payload = payload


def _trust_proxy() -> bool:
    return os.environ.get("BT_TRUST_PROXY", "").strip().lower() in {"1", "true", "yes", "on"}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response


class ContentLengthGuardMiddleware(BaseHTTPMiddleware):
    """Reject absurd Content-Length before Starlette parses the body.

    The per-file gates in dependencies run post-parse (Starlette already
    spooled the parts); this is the only true pre-parse defense.
    """

    async def dispatch(self, request: Request, call_next):
        if _body_too_large(request.headers):
            return JSONResponse(
                {"error": "file_too_large", "detail": "request body too large"},
                status_code=413,
            )
        return await call_next(request)


class InferenceTimeoutMiddleware(BaseHTTPMiddleware):
    _TIMEOUT_SECONDS = _env_float("BT_INFERENCE_TIMEOUT", 120.0)
    _MAX_CONCURRENT = _env_int("BT_MAX_CONCURRENT_INFERENCE", 64)

    def __init__(self, app: Any):
        super().__init__(app)
        self._semaphore = asyncio.Semaphore(self._MAX_CONCURRENT)

    async def dispatch(self, request: Request, call_next):
        if _norm_path(request.url.path) in RequestIDMiddleware._INFERENCE_PATHS:
            # Approximate shed: locked() check races acquire, so overshoot by
            # a few is possible — fine for overload protection, not accounting.
            if self._semaphore.locked():
                return JSONResponse(
                    {"error": "overloaded", "detail": "too many concurrent inferences"},
                    status_code=503,
                    headers={"Retry-After": "5"},
                )
            async with self._semaphore:
                try:
                    return await asyncio.wait_for(call_next(request), timeout=self._TIMEOUT_SECONDS)
                except (TimeoutError, asyncio.CancelledError):
                    return JSONResponse(
                        {
                            "error": "inference_timeout",
                            "detail": f"exceeded {self._TIMEOUT_SECONDS}s",
                        },
                        status_code=504,
                    )
        return await call_next(request)


class AuthRateLimitMiddleware(BaseHTTPMiddleware):
    _MAX_REQUESTS = _env_int("BT_RATE_LIMIT", 120)
    _WINDOW_SECONDS = 60.0
    _MAX_CLIENTS = 10_000

    def __init__(self, app: Any):
        super().__init__(app)
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _client_key(self, request: Request) -> str:
        if _trust_proxy():
            fwd = request.headers.get("x-forwarded-for")
            if fwd:
                return fwd.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def _gate(self, request: Request) -> None:
        key = self._client_key(request)
        now = time.perf_counter()
        with self._lock:
            if len(self._hits) > self._MAX_CLIENTS:
                self._hits = {
                    k: [t for t in v if now - t < self._WINDOW_SECONDS]
                    for k, v in self._hits.items()
                    if any(now - t < self._WINDOW_SECONDS for t in v)
                }
                if len(self._hits) > self._MAX_CLIENTS:
                    self._hits.clear()
            window = [t for t in self._hits.get(key, []) if now - t < self._WINDOW_SECONDS]
            if len(window) >= self._MAX_REQUESTS:
                raise _AuthError(
                    429,
                    {
                        "error": "rate_limited",
                        "detail": f"max {self._MAX_REQUESTS} requests per 60s",
                    },
                )
            window.append(now)
            self._hits[key] = window
        if _API_TOKEN is not None:
            header = request.headers.get("authorization", "")
            scheme, _, supplied = header.partition(" ")
            if scheme.lower() != "bearer":
                supplied = ""
            if not hmac.compare_digest(supplied.encode(), _API_TOKEN.encode()):
                raise _AuthError(
                    401,
                    {"error": "unauthorized", "detail": "missing or invalid bearer token"},
                )

    async def dispatch(self, request: Request, call_next):
        if _norm_path(request.url.path) not in RequestIDMiddleware._INFERENCE_PATHS:
            return await call_next(request)
        try:
            self._gate(request)
        except _AuthError as e:
            return JSONResponse(e.payload, status_code=e.status)
        return await call_next(request)


from brain_tumor.inference.service import _request_id_var, set_request_id  # noqa: E402


class RequestIDMiddleware(BaseHTTPMiddleware):
    _INFERENCE_PATHS = {
        "/classify",
        "/segment",
        "/localize",
        "/quality",
        "/consistency",
        "/analyze",
        "/analyze_batch",
        "/reliability",
        "/explain",
    }

    async def dispatch(self, request: Request, call_next):
        raw = request.headers.get("x-request-id")
        req_id = _safe_request_id(raw) if raw else set_request_id()
        token = _request_id_var.set(req_id)
        try:
            response = await call_next(request)
        finally:
            _request_id_var.reset(token)
        if _norm_path(request.url.path) in self._INFERENCE_PATHS:
            _count_request(_norm_path(request.url.path), response.status_code)
        response.headers["x-request-id"] = req_id
        return response


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_INTEGRITY_FILES = {
    "clf_checkpoint": "checkpoints/CLS-001/best.pt",
    "seg_checkpoint": "checkpoints/SEG-001/best.pt",
    "clf_calibration": "outputs/CLS-001/calibration_frozen.json",
    "seg_norm": "outputs/SEG-001/metrics.json",
    "cls_config": "configs/experiment/CLS-001.yaml",
    "seg_config": "configs/experiment/SEG-001.yaml",
}


def _sha256_file(path: str | Path) -> str | None:
    full = _PROJECT_ROOT / path
    if not full.exists():
        return None
    h = hashlib.sha256()
    with full.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _integrity_report() -> dict[str, str | None]:
    return {k: _sha256_file(v) for k, v in _INTEGRITY_FILES.items()}


_INTEGRITY_TTL_SECONDS = 300.0
_INTEGRITY_CACHE: dict[str, Any] = {"at": 0.0, "value": None}
_INTEGRITY_CACHE_LOCK = threading.Lock()


def _integrity_report_cached() -> dict[str, str | None]:
    with _INTEGRITY_CACHE_LOCK:
        now = time.time()
        if (
            _INTEGRITY_CACHE["value"] is None
            or now - _INTEGRITY_CACHE["at"] >= _INTEGRITY_TTL_SECONDS
        ):
            _INTEGRITY_CACHE["value"] = _integrity_report()
            _INTEGRITY_CACHE["at"] = now
        return _INTEGRITY_CACHE["value"]


from dependencies import API_DISCLAIMER  # noqa: E402 — single source (see dependencies)


class _Payload(BaseModel):
    model_config = ConfigDict(extra="allow")


class HealthPayload(_Payload):
    status: str
    models: dict[str, str]
    calibration: dict[str, Any] | str
    version: str
    integrity: dict[str, Any] | None = None
    disclaimer: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail fast on prod misconfiguration at startup, not at import: imports
    # must stay safe for tooling (OpenAPI export, route inspection, tests).
    _require_auth()
    yield


app = FastAPI(
    title="BrainTumor-MajorProject",
    version="0.1.0",
    description=API_DISCLAIMER + " Every inference payload embeds this notice in `disclaimer`.",
    lifespan=lifespan,
)

_LABEL_PATHS = RequestIDMiddleware._INFERENCE_PATHS


@app.middleware("http")
async def _request_latency_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    path = _norm_path(request.url.path)
    REQUEST_LATENCY.labels(endpoint=path if path in _LABEL_PATHS else "other").observe(
        time.perf_counter() - start
    )
    return response


# Registration order: first-added = innermost. SecurityHeaders is added LAST
# so it is outermost and its headers cover short-circuit 401/429/504/503;
# RequestID stays second-outermost so short-circuits are still counted.
app.add_middleware(ContentLengthGuardMiddleware)
app.add_middleware(InferenceTimeoutMiddleware)
app.add_middleware(AuthRateLimitMiddleware)
app.add_middleware(RequestIDMiddleware)
app.add_middleware(SecurityHeadersMiddleware)

# Backward-compat re-exports: REL-002 regression tests read these bounds off
# the `main` module. Canonical definitions live in dependencies.
from dependencies import (  # noqa: E402,I001
    API_DISCLAIMER as API_DISCLAIMER,
    _LIMIT as _LIMIT,
    _MAX_BATCH_AGGREGATE_BYTES as _MAX_BATCH_AGGREGATE_BYTES,
    _MAX_BATCH_AGGREGATE_PIXELS as _MAX_BATCH_AGGREGATE_PIXELS,
    _MAX_BATCH_FILES as _MAX_BATCH_FILES,
    _service as _service,
    get_service as get_service,
)
from routers import analysis, classification, segmentation  # noqa: E402

app.include_router(classification.router)
app.include_router(segmentation.router)
app.include_router(analysis.router)


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type="text/plain")


@app.get("/health", response_model=HealthPayload)
def health():
    svc = get_service()
    seg = "loaded" if svc.segmentation_available else "unavailable"
    clf = "loaded" if svc.clf is not None else "unavailable"
    status = "ok" if (seg == "loaded" and clf == "loaded") else "degraded"
    integrity = _integrity_report_cached()
    integrity_ok = all(v is not None for v in integrity.values())
    return {
        "status": status,
        "models": {"classifier": clf, "segmenter": seg},
        "calibration": {"T": svc.T, "tau1": svc.tau1, "tau2": svc.tau2}
        if clf == "loaded"
        else "unavailable",
        "version": "0.1.0",
        "integrity": {"artifacts": integrity, "all_present": integrity_ok},
        "disclaimer": API_DISCLAIMER,
    }
