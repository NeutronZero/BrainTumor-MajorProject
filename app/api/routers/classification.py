"""Classification endpoints: /classify, /analyze, /analyze_batch."""

from __future__ import annotations

from dependencies import (
    _MAX_BATCH_AGGREGATE_BYTES,
    _MAX_BATCH_AGGREGATE_PIXELS,
    _MAX_BATCH_FILES,
    _batch_limit_response,
    _decode,
    _error_response,
    _image,
    _read_bounded,
    _service,  # noqa: F401 — backward-compat alias; handlers use get_service()
    _upload_size,
    _with_disclaimer,
    get_service,
)
from fastapi import APIRouter, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter()


class _Payload(BaseModel):
    model_config = ConfigDict(extra="allow")


class ClassifyPayload(_Payload):
    predicted_class: str
    probabilities: dict[str, float]
    confidence: float
    classification_state: str
    disclaimer: str


class AnalyzePayload(_Payload):
    predicted_class: str
    probabilities: dict[str, float]
    confidence: float
    classification_state: str
    segmentation_state: str
    localization: dict[str, object]
    warnings: list[str]
    system_state: str
    quality: dict[str, object]
    consistency: dict[str, object] | None = Field(default=None, exclude_if=lambda v: v is None)
    reliability: dict[str, object]
    disclaimer: str


def _enrich_result(img, raw: bytes, result, consistency_probes: bool = True) -> dict:
    """Thread quality/consistency/reliability onto an analyze() result.

    Shared by /analyze and /analyze_batch (were duplicated verbatim).
    """
    svc = get_service()
    payload = result.model_dump()
    qual = svc.quality(raw)
    payload["quality"] = qual
    con = None
    if consistency_probes:
        con = svc.consistency(img, clean_pred=result.predicted_class)
        payload["consistency"] = con
    payload["reliability"] = svc.reliability(img, raw=raw, result=result, con=con, qual=qual)
    return _with_disclaimer(payload)


@router.post("/classify", response_model=ClassifyPayload)
async def classify(file: UploadFile) -> JSONResponse | dict:
    img, err = await _image(file)
    if err is not None:
        return err
    try:
        return _with_disclaimer(get_service().classify(img))
    except Exception:
        return _error_response()


@router.post("/analyze", response_model=AnalyzePayload)
async def analyze(file: UploadFile, consistency_probes: bool = True) -> JSONResponse | dict:
    data, err = await _read_bounded(file)
    if err is not None:
        return err
    assert data is not None  # _read_bounded returns data iff err is None
    img, err = _decode(data)
    if err is not None:
        return err
    try:
        return _enrich_result(img, data, get_service().analyze(img), consistency_probes)
    except Exception:
        return _error_response()


@router.post("/analyze_batch", response_model=list[AnalyzePayload])
async def analyze_batch(
    files: list[UploadFile], consistency_probes: bool = True
) -> JSONResponse | list:
    if not files:
        return []

    if len(files) > _MAX_BATCH_FILES:
        return _batch_limit_response("too_many_files", f"max {_MAX_BATCH_FILES} files per batch")

    declared_total = 0
    for f in files:
        declared_total += await _upload_size(f)
    if declared_total > _MAX_BATCH_AGGREGATE_BYTES:
        return _batch_limit_response(
            "aggregate_too_large",
            f"aggregate limit {_MAX_BATCH_AGGREGATE_BYTES} bytes",
        )

    images = []
    raw_bytes_list = []
    decoded_pixels = 0
    for file in files:
        data, err = await _read_bounded(file)
        if err is not None:
            return err
        assert data is not None  # _read_bounded returns data iff err is None
        img, err = _decode(data)
        if err is not None:
            return err
        decoded_pixels += img.width * img.height
        if decoded_pixels > _MAX_BATCH_AGGREGATE_PIXELS:
            return _batch_limit_response(
                "aggregate_too_large",
                f"aggregate decoded-pixel limit {_MAX_BATCH_AGGREGATE_PIXELS}",
            )
        images.append(img)
        raw_bytes_list.append(data)

    try:
        results = get_service().analyze_batch(images)
        return [
            _enrich_result(images[i], raw_bytes_list[i], result, consistency_probes)
            for i, result in enumerate(results)
        ]
    except Exception:
        return _error_response()
