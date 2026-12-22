"""OpenAI Whisper (reference PyTorch implementation), pretrained weights."""

from __future__ import annotations

from typing import Any

from stt_app.audio.steps import resample
from stt_app.audio.types import AudioData
from stt_app.config import Settings
from stt_app.engines.base import SpeechEngine


class OpenAIWhisperEngine(SpeechEngine):
    """Local Whisper inference with ``openai-whisper``."""

    name = "whisper"
    label = "OpenAI Whisper"
    module = "whisper"

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._settings = settings
        self._model: Any = None

    @property
    def model_name(self) -> str:
        return self._settings.whisper_model

    def _load(self) -> None:
        import whisper

        self._model = whisper.load_model(
            self._settings.whisper_model,
            device=self._settings.device,
            download_root=self._settings.model_dir,
        )

    def _transcribe(self, audio: AudioData, language: str) -> str:
        # A NumPy array is passed directly, so Whisper does not call ffmpeg itself.
        result = self._model.transcribe(
            resample(audio).samples,
            language=language,
            beam_size=self._settings.beam_size,
            fp16=self._settings.device == "cuda",
        )
        return str(result["text"])
