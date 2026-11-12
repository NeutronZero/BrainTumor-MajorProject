"""Shared dependencies for API routers."""

from __future__ import annotations

import io
import logging
from typing import Any

import filetype
from fastapi import UploadFile
from fastapi.responses import JSONResponse
from PIL import ImageFile

from brain_tumor.inference.service import get_request_id
from brain_tumor.quality.gate import MAX_BYTES as _LIMIT, _MAX_PIXELS

ImageFile.LOAD_TRUNCATED_IMAGES = False

_log = logging.getLogger("brain_tumor.api")

from brain_tumor.inference.service import InferenceService  # noqa: E402

_service = InferenceService.from_registry()


def get_service() -> InferenceService:
    """Single accessor for the shared InferenceService.

    Routers and /health must call this per-request instead of binding the
    module-global by value: by-value copies silently diverge under
    monkeypatching (security tests false-pass) and under dual imports
    (checkpoints load twice). The `_service` name stays importable for
    backward compatibility only.
    """
    return _service


API_DISCLAIMER = (
    "Engineering prototype output \u2014 not a medical diagnosis. "
    "Not a certified medical device; never use for clinical "
    "diagnosis, triage, or therapy planning. Research use only "
    "(retrospective BRISC 2025 data)."
)

_ALLOWED = ("image/jpeg", "image/png", "image/bmp", "image/tiff")

_MAX_BATCH_FILES = 8
_MAX_BATCH_AGGREGATE_BYTES = 32 * 1024 * 1024
_MAX_BATCH_AGGREGATE_PIXELS = 64_000_000

_ALLOWED_MIME = {"jpeg", "png", "bmp", "tiff"}
_ALLOWED_EXTS = {"jpg", "jpeg", "png", "bmp", "tif", "tiff"}


def _with_disclaimer(result: dict) -> dict:
    return {**result, "disclaimer": API_DISCLAIMER}


def _batch_limit_response(error: str, detail: str) -> JSONResponse:
    return JSONResponse({"error": error, "detail": detail}, status_code=413)


async def _upload_size(file: UploadFile) -> int:
    """Best-effort declared size for batch pre-accounting only.

    Never a security gate: Starlette's `.size` is sender-declared and the
    authoritative cap is the bounded read + post-read length check in
    `_read_bounded`.
    """
    size = getattr(file, "size", None)
    if size is None:
        pos = file.file.tell()
        file.file.seek(0, 2)
        size = file.file.tell()
        file.file.seek(pos)
    return size


async def _read_bounded(file: UploadFile) -> tuple[bytes | None, JSONResponse | None]:
    # Gate 1: declared content-type allowlist (spoofable — sniff is Gate 3).
    if file.content_type not in _ALLOWED:
        return None, JSONResponse(
            {
                "error": "unsupported_type",
                "detail": f"content-type {file.content_type} not supported",
            },
            status_code=415,
        )
    # Gate 2: bounded read — never trust `.size`; read at most _LIMIT+1 and
    # re-verify length, so a lying size cannot land oversize bytes in RAM.
    data = await file.read(_LIMIT + 1)
    if len(data) > _LIMIT:
        return None, JSONResponse(
            {"error": "file_too_large", "detail": "limit 10MB"}, status_code=413
        )
    # Gate 3: positive-mismatch-only sniff (unknown kinds defer to PIL -> 422).
    try:
        kind = filetype.guess(data)
    except Exception:
        kind = None
    if kind is not None and (kind.mime not in _ALLOWED or kind.extension not in _ALLOWED_EXTS):
        return None, JSONResponse(
            {"error": "unsupported_type", "detail": f"sniffed {kind.mime} not supported"},
            status_code=415,
        )
    return data, None


def _decode(data: bytes) -> tuple[Any, JSONResponse | None]:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = _MAX_PIXELS
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        return None, JSONResponse(
            {"error": "undecodable_image", "detail": "cannot decode upload"}, status_code=422
        )
    return img, None


async def _image(file: UploadFile) -> tuple[Any, JSONResponse | None]:
    data, err = await _read_bounded(file)
    if err is not None:
        return None, err
    assert data is not None  # _read_bounded returns data iff err is None
    return _decode(data)


def _error_response() -> JSONResponse:
    # Generic client envelope (no stack/paths/type names), full server-side
    # signal: without this log every 500 is undebuggable.
    _log.exception("inference failed request_id=%s", get_request_id())
    return JSONResponse(
        {"error": "inference_failed", "detail": "inference could not be completed"},
        status_code=500,
    )
