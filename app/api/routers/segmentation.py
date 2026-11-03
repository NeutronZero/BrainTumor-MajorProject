"""Segmentation endpoints: /segment, /localize."""

from __future__ import annotations

from dependencies import (
    _error_response,
    _image,
    _service,  # noqa: F401 — backward-compat alias; handlers use get_service()
    _with_disclaimer,
    get_service,
)
from fastapi import APIRouter, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

router = APIRouter()


class _Payload(BaseModel):
    model_config = ConfigDict(extra="allow")


class SegmentPayload(_Payload):
    segmentation_state: str
    localization: dict[str, object]
    warnings: list[str]
    disclaimer: str


class LocalizePayload(_Payload):
    bbox: tuple[int, int, int, int] | None
    centroid: tuple[float, float] | None
    area_pixels: int
    disclaimer: str


@router.post("/segment", response_model=SegmentPayload)
async def segment(file: UploadFile) -> JSONResponse | dict:
    img, err = await _image(file)
    if err is not None:
        return err
    try:
        s = get_service().segment(img)
        s["localization"] = s["localization"].model_dump()
        return _with_disclaimer(s)
    except Exception:
        return _error_response()


@router.post("/localize", response_model=LocalizePayload)
async def localize(file: UploadFile) -> JSONResponse | dict:
    img, err = await _image(file)
    if err is not None:
        return err
    try:
        return _with_disclaimer(get_service().localize(img).model_dump())
    except Exception:
        return _error_response()
