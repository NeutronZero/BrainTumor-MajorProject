"""Analysis endpoints: /quality, /consistency, /reliability, /explain."""

from __future__ import annotations

from dependencies import (
    _decode,
    _error_response,
    _image,
    _read_bounded,
    _service,  # noqa: F401 — backward-compat alias; handlers use get_service()
    _with_disclaimer,
    get_service,
)
from fastapi import APIRouter, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter()


class _Payload(BaseModel):
    model_config = ConfigDict(extra="allow")


class QualityPayload(_Payload):
    verdict: str
    failed: list[str]
    facts: dict[str, object]
    disclaimer: str


class ConsistencyPayload(_Payload):
    k: int
    sigma: float
    clean_pred: str
    agreement_fraction: float
    flagged: bool
    disclaimer: str


class ReliabilityPayload(_Payload):
    classification: dict[str, object]
    consistency: dict[str, object]
    quality: dict[str, object]
    segmentation: dict[str, object]
    localization: dict[str, object]
    reliability: dict[str, object]
    system_state_unchanged: str
    disclaimer: str


class ExplainPayload(_Payload):
    predicted_class: str
    probabilities: dict[str, float]
    confidence: float
    classification_state: str
    segmentation_state: str
    localization: dict[str, object]
    warnings: list[str]
    system_state: str
    consistency: dict[str, object]
    quality: dict[str, object] | None = Field(default=None, exclude_if=lambda v: v is None)
    gradcam: dict[str, object]
    segmentation_vis: dict[str, object] | None
    report_text: str
    disclaimer: str


@router.post("/quality", response_model=QualityPayload)
async def quality(file: UploadFile) -> JSONResponse | dict:
    data, err = await _read_bounded(file)
    if err is not None:
        return err
    assert data is not None  # _read_bounded returns data iff err is None
    try:
        return _with_disclaimer(get_service().quality(data))
    except Exception:
        return _error_response()


@router.post("/consistency", response_model=ConsistencyPayload)
async def consistency(file: UploadFile) -> JSONResponse | dict:
    img, err = await _image(file)
    if err is not None:
        return err
    try:
        return _with_disclaimer(get_service().consistency(img))
    except Exception:
        return _error_response()


@router.post("/reliability", response_model=ReliabilityPayload)
async def reliability(file: UploadFile) -> JSONResponse | dict:
    data, err = await _read_bounded(file)
    if err is not None:
        return err
    assert data is not None  # _read_bounded returns data iff err is None
    img, err = _decode(data)
    if err is not None:
        return err
    try:
        return _with_disclaimer(get_service().reliability(img, raw=data))
    except Exception:
        return _error_response()


@router.post("/explain", response_model=ExplainPayload)
async def explain(file: UploadFile) -> JSONResponse | dict:
    data, err = await _read_bounded(file)
    if err is not None:
        return err
    assert data is not None  # _read_bounded returns data iff err is None
    img, err = _decode(data)
    if err is not None:
        return err
    try:
        return _with_disclaimer(get_service().explain(img, raw=data))
    except Exception:
        return _error_response()
