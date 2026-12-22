"""API response models."""

from __future__ import annotations

from pydantic import BaseModel


class EngineInfo(BaseModel):
    name: str
    label: str
    model: str
    installed: bool
    local: bool


class Options(BaseModel):
    engines: list[EngineInfo]
    preprocessing: list[str]
    default_engine: str
    default_preprocessing: str
    default_language: str
    extensions: list[str]
    max_upload_mb: int


class Health(BaseModel):
    status: str
    version: str


class TranscriptionResponse(BaseModel):
    text: str
    engine: str
    model: str
    preprocessing: str
    language: str
    audio_seconds: float
    preprocessing_seconds: float
    model_load_seconds: float
    inference_seconds: float
    rtf: float
    wer: float | None = None
    cer: float | None = None
