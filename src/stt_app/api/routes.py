"""HTTP endpoints."""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile

from stt_app import __version__
from stt_app.api import schemas
from stt_app.audio import PRESETS, SUPPORTED_EXTENSIONS
from stt_app.errors import UnsupportedFormatError, UploadTooLargeError
from stt_app.evaluation.metrics import error_rates
from stt_app.evaluation.text import normalize_standard
from stt_app.services.transcription import TranscriptionService

router = APIRouter()


def _service(request: Request) -> TranscriptionService:
    service: TranscriptionService = request.app.state.service
    return service


@router.get("/health", response_model=schemas.Health)
def health() -> schemas.Health:
    """Liveness only: no model is loaded and no network call is made."""
    return schemas.Health(status="ok", version=__version__)


@router.get("/api/options", response_model=schemas.Options)
def options(request: Request) -> schemas.Options:
    service = _service(request)
    settings = service.settings
    return schemas.Options(
        engines=[
            schemas.EngineInfo(
                name=engine.name,
                label=engine.label,
                model=engine.model_name,
                installed=engine.is_installed(),
                local=engine.is_local,
            )
            for engine in service.registry.all()
        ],
        preprocessing=list(PRESETS),
        default_engine=settings.default_engine,
        default_preprocessing=settings.default_preprocessing,
        default_language=settings.language,
        extensions=sorted(SUPPORTED_EXTENSIONS),
        max_upload_mb=settings.max_upload_mb,
    )


# A plain ``def`` endpoint runs in a worker thread, so inference never blocks the event loop.
@router.post("/api/transcribe", response_model=schemas.TranscriptionResponse)
def transcribe(
    request: Request,
    file: Annotated[UploadFile, File()],
    engine: Annotated[str | None, Form()] = None,
    preprocessing: Annotated[str | None, Form()] = None,
    language: Annotated[str | None, Form()] = None,
    reference: Annotated[str | None, Form(max_length=20_000)] = None,
) -> schemas.TranscriptionResponse:
    service = _service(request)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Unsupported file type. Use one of: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )
    if (file.size or 0) > service.settings.max_upload_bytes:
        raise UploadTooLargeError(f"File exceeds {service.settings.max_upload_mb} MB.")

    # The client's file name is never used as a path.
    with tempfile.TemporaryDirectory(prefix="stt-") as workdir:
        target = Path(workdir) / f"upload{suffix}"
        with target.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)
        result = service.transcribe_file(target, engine, preprocessing, language)

    response = schemas.TranscriptionResponse(**asdict(result), rtf=result.rtf)
    if reference and normalize_standard(reference):
        rates = error_rates([reference], [result.text])
        response.wer, response.cer = rates.wer, rates.cer
    return response
