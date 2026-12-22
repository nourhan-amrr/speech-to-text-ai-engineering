"""Faster-Whisper (CTranslate2), pretrained weights."""

from __future__ import annotations

from typing import Any

from stt_app.audio.steps import resample
from stt_app.audio.types import AudioData
from stt_app.config import Settings
from stt_app.engines.base import SpeechEngine


class FasterWhisperEngine(SpeechEngine):
    """Local Whisper inference with ``faster-whisper``."""

    name = "faster_whisper"
    label = "Faster-Whisper"
    module = "faster_whisper"

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._settings = settings
        self._model: Any = None

    @property
    def model_name(self) -> str:
        return self._settings.faster_whisper_model

    def _load(self) -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self._settings.faster_whisper_model,
            device=self._settings.device,
            compute_type=self._settings.compute_type,
            download_root=self._settings.model_dir,
        )

    def _transcribe(self, audio: AudioData, language: str) -> str:
        segments, _info = self._model.transcribe(
            resample(audio).samples, language=language, beam_size=self._settings.beam_size
        )
        # ``segments`` is lazy: joining it is what actually runs inference.
        return "".join(segment.text for segment in segments)
