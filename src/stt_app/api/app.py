"""FastAPI application factory, middleware and error handling."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from stt_app import __version__
from stt_app.api.routes import router
from stt_app.config import Settings, get_settings
from stt_app.engines import EngineRegistry
from stt_app.errors import STTError
from stt_app.logging_config import configure_logging, request_id_var
from stt_app.services.transcription import TranscriptionService

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
_MULTIPART_OVERHEAD = 128 * 1024


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "request_id": request_id_var.get()}},
    )


def create_app(settings: Settings | None = None, registry: EngineRegistry | None = None) -> FastAPI:
    """Build the app. ``registry`` can be injected for tests."""
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_format)
    app = FastAPI(title="Speech-to-Text API", version=__version__)
    app.state.service = TranscriptionService(
        settings, registry or EngineRegistry.from_settings(settings)
    )

    @app.middleware("http")
    async def guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        token = request_id_var.set(uuid.uuid4().hex[:12])
        try:
            response = _reject_oversized(request) or await call_next(request)
            response.headers["X-Request-ID"] = request_id_var.get()
            response.headers["X-Content-Type-Options"] = "nosniff"
            if request.url.path == "/" or request.url.path.startswith("/static"):
                response.headers["Content-Security-Policy"] = "default-src 'self'; media-src blob:"
            return response
        except Exception:
            logger.exception("Unhandled error")
            return _error(500, "internal_error", "Unexpected server error.")
        finally:
            request_id_var.reset(token)

    def _reject_oversized(request: Request) -> Response | None:
        """Refuse big bodies before they are parsed and spooled to disk."""
        if request.method != "POST":
            return None
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return _error(411, "length_required", "A Content-Length header is required.")
        if int(length) > settings.max_upload_bytes + _MULTIPART_OVERHEAD:
            return _error(413, "upload_too_large", f"File exceeds {settings.max_upload_mb} MB.")
        return None

    @app.exception_handler(STTError)
    async def handle_stt_error(_: Request, exc: STTError) -> JSONResponse:
        logger.warning("%s: %s", exc.code, exc)
        return _error(exc.status_code, exc.code, str(exc))

    @app.exception_handler(RequestValidationError)
    async def handle_validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        fields = ", ".join(str(error["loc"][-1]) for error in exc.errors())
        return _error(422, "invalid_request", f"Invalid or missing field(s): {fields}.")

    app.include_router(router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
