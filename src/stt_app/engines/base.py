"""The interface every engine implements."""

from __future__ import annotations

import importlib.util
import logging
import threading
import time
from abc import ABC, abstractmethod

from stt_app.audio.types import AudioData
from stt_app.errors import EngineUnavailableError, STTError, TranscriptionError

logger = logging.getLogger(__name__)


class SpeechEngine(ABC):
    """A pretrained speech recogniser with lazy, thread-safe model loading."""

    name: str
    label: str
    module: str  # import name of the required library
    is_local: bool = True

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the model or service in use."""

    def is_installed(self) -> bool:
        """Whether the library is importable. Does not download or load a model."""
        return importlib.util.find_spec(self.module) is not None

    def load(self) -> float:
        """Load the model once. Returns the seconds spent loading (0 if already loaded)."""
        with self._lock:
            if self._loaded:
                return 0.0
            if not self.is_installed():
                raise EngineUnavailableError(f"{self.label} is not installed.")
            started = time.perf_counter()
            try:
                self._load()
            except STTError:
                raise
            except Exception as exc:
                logger.exception("Could not load engine %s", self.name)
                raise EngineUnavailableError(
                    f"{self.label} could not load its model. See the server log."
                ) from exc
            self._loaded = True
            return time.perf_counter() - started

    def transcribe(self, audio: AudioData, language: str) -> str:
        """Transcribe mono audio. ``language`` is an ISO 639-1 code such as ``en``."""
        self.load()
        with self._lock:  # the underlying models are not guaranteed thread-safe
            try:
                return self._transcribe(audio, language).strip()
            except STTError:
                raise
            except Exception as exc:
                logger.exception("Engine %s failed", self.name)
                raise TranscriptionError(f"{self.label} failed to transcribe.") from exc

    @abstractmethod
    def _load(self) -> None: ...

    @abstractmethod
    def _transcribe(self, audio: AudioData, language: str) -> str: ...
