"""audit-001 fixes: regression tests for H1/H2 + mediums (TDD RED first)."""

import io
import logging
import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app" / "api"))


def _png_bytes(size_px: int = 32) -> bytes:
    from PIL import Image

    img = Image.new("RGB", (size_px, size_px), (40, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client():
    import main as api_main
    from fastapi.testclient import TestClient

    return TestClient(api_main.app)


@pytest.fixture()
def token_env(monkeypatch):
    monkeypatch.setattr("main._API_TOKEN", "test-token-123")


def _latency_endpoints():
    import main as api_main

    out = set()
    for metric in api_main.REQUEST_LATENCY.collect():
        for s in metric.samples:
            ep = s.labels.get("endpoint")
            if ep is not None:
                out.add(ep)
    return out


# H1: unbounded Prometheus label cardinality -----------------------------------
def test_latency_unknown_path_uses_other_label(client):
    path = f"/nope-{uuid.uuid4().hex[:12]}"
    r = client.get(path)
    assert r.status_code == 404
    endpoints = _latency_endpoints()
    assert path not in endpoints
    assert "other" in endpoints


# H2: declared-size trust + unbounded read --------------------------------------
def test_read_bounded_rejects_lying_size():
    import asyncio

    import dependencies as deps
    from fastapi import UploadFile as FastAPIUploadFile
    from starlette.datastructures import Headers

    async def _go():
        body = _png_bytes() + b"\x00" * (deps._LIMIT + 1)
        upload = FastAPIUploadFile(
            file=io.BytesIO(body),
            filename="big.png",
            size=10,  # lies: declares 10 bytes
            headers=Headers({"content-type": "image/png"}),
        )
        return await deps._read_bounded(upload)

    data, err = asyncio.run(_go())
    assert data is None
    assert err is not None
    assert err.status_code == 413


# N1: security headers on short-circuit responses --------------------------------
def test_401_carries_security_headers(client, token_env):
    r = client.post("/classify", files={"file": ("t.png", _png_bytes(), "image/png")})
    assert r.status_code == 401
    assert r.headers.get("x-content-type-options") == "nosniff"
    assert r.headers.get("x-frame-options") == "DENY"


# N3: silent 500s -----------------------------------------------------------------
def test_error_response_logs_exception(caplog):
    import dependencies as deps

    with caplog.at_level(logging.ERROR, logger="brain_tumor.api"):
        resp = deps._error_response()
    assert resp.status_code == 500
    assert any("inference failed" in (rec.getMessage() or "") for rec in caplog.records)


# N4: split-brain _service ---------------------------------------------------------
def test_service_single_source():
    import dependencies as deps
    import main as api_main
    from routers import analysis, classification, segmentation

    svc = deps.get_service()
    assert svc is deps._service
    assert api_main.get_service() is svc
    assert classification.get_service() is svc
    assert segmentation.get_service() is svc
    assert analysis.get_service() is svc


# DISCLAIMER single source ----------------------------------------------------------
def test_disclaimer_single_source():
    import dependencies as deps
    import main as api_main

    assert api_main.API_DISCLAIMER is deps.API_DISCLAIMER


# HealthPayload integrity -------------------------------------------------------------
def test_health_payload_declares_integrity():
    import main as api_main

    assert "integrity" in api_main.HealthPayload.model_fields


# N5: calibration semantic validation ---------------------------------------------------
@pytest.mark.parametrize(
    "bad",
    [
        {"temperature": 0, "tau1": 0.5, "tau2": 0.5},
        {"temperature": -1.0, "tau1": 0.5, "tau2": 0.5},
        {"temperature": 1.0, "tau1": 1.5, "tau2": 0.5},
        {"temperature": 1.0, "tau1": 0.5, "tau2": float("nan")},
    ],
)
def test_calibration_rejects_bad_values(bad):
    from brain_tumor.inference.service import _validate_calibration

    with pytest.raises(RuntimeError):
        _validate_calibration(bad)


# Content-Length pre-parse guard ----------------------------------------------------------
def test_body_guard_rejects_oversize_content_length():
    import main as api_main

    assert api_main._body_too_large({"content-length": str(100 * 1024 * 1024)}) is True
    assert api_main._body_too_large({"content-length": "100"}) is False
    assert api_main._body_too_large({}) is False


# Request-ID cap ---------------------------------------------------------------------------
def test_request_id_capped():
    import main as api_main

    assert len(api_main._safe_request_id("x" * 500)) <= 128


# N2: CancelledError -> 504 ------------------------------------------------------------------
def test_timeout_maps_cancelled_to_504():
    import asyncio

    import main as api_main
    from starlette.requests import Request

    mw = api_main.InferenceTimeoutMiddleware(app=None)

    async def _cancelled(request):
        raise asyncio.CancelledError

    async def _go():
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/analyze",
            "headers": [],
            "query_string": b"",
            "client": ("t", 1),
        }
        return await mw.dispatch(Request(scope), _cancelled)

    resp = asyncio.run(_go())
    assert resp.status_code == 504


# Import-time auth gate moved to lifespan ------------------------------------------------------
def test_import_safe_in_production_without_token():
    import subprocess

    env = {
        "BT_ENV": "production",
        "PATH": __import__("os").environ.get("PATH", ""),
        "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", ""),
        "PYTHONPATH": __import__("os").pathsep.join(
            [
                str(Path(__file__).resolve().parents[2] / "src"),
                str(Path(__file__).resolve().parents[2] / "scripts"),
                str(Path(__file__).resolve().parents[2] / "app" / "api"),
            ]
        ),
    }
    proc = subprocess.run(
        [sys.executable, "-c", "import main"],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parents[2] / "app" / "api"),
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
