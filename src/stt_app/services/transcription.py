"""Use case: decode, preprocess and transcribe one recording, with timings."""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from stt_app.audio import build_pipeline, load_audio
from stt_app.config import Settings
from stt_app.engines import EngineRegistry
from stt_app.errors import BusyError, InvalidRequestError

logger = logging.getLogger(__name__)
_LANGUAGE = re.compile(r"[a-z]{2,3}")


@dataclass(frozen=True)
class TranscriptionResult:
    """Transcript plus timing. ``rtf`` is inference time divided by audio duration."""

    text: str
    engine: str
    model: str
    preprocessing: str
    language: str
    audio_seconds: float
    preprocessing_seconds: float
    model_load_seconds: float
    inference_seconds: float

    @property
    def rtf(self) -> float:
        return self.inference_seconds / self.audio_seconds


class TranscriptionService:
    """Coordinates the pipeline and engines, limiting concurrent jobs."""

    def __init__(self, settings: Settings, registry: EngineRegistry) -> None:
        self.settings = settings
        self.registry = registry
        self._slots = threading.BoundedSemaphore(settings.max_concurrent_jobs)

    def transcribe_file(
        self,
        path: str | Path,
        engine: str | None = None,
        preprocessing: str | None = None,
        language: str | None = None,
    ) -> TranscriptionResult:
        recognizer = self.registry.get(engine or self.settings.default_engine)
        preset = preprocessing or self.settings.default_preprocessing
        pipeline = build_pipeline(preset)
        code = (language or self.settings.language).lower()
        if not _LANGUAGE.fullmatch(code):
            raise InvalidRequestError("Language must be a code such as 'en' or 'ar'.")

        if not self._slots.acquire(timeout=self.settings.queue_timeout_seconds):
            raise BusyError("The server is busy. Try again shortly.")
        try:
            started = time.perf_counter()
            audio = pipeline(load_audio(path, self.settings.max_audio_seconds))
            preprocessing_seconds = time.perf_counter() - started
            load_seconds = recognizer.load()  # excluded from inference time
            started = time.perf_counter()
            text = recognizer.transcribe(audio, code)
            inference_seconds = time.perf_counter() - started
        finally:
            self._slots.release()

        result = TranscriptionResult(
            text=text,
            engine=recognizer.name,
            model=recognizer.model_name,
            preprocessing=preset,
            language=code,
            audio_seconds=audio.duration,
            preprocessing_seconds=preprocessing_seconds,
            model_load_seconds=load_seconds,
            inference_seconds=inference_seconds,
        )
        logger.info(
            "Transcribed %.2fs audio with %s in %.2fs (RTF %.3f)",
            result.audio_seconds, result.engine, result.inference_seconds, result.rtf,
        )  # fmt: skip
        return result
