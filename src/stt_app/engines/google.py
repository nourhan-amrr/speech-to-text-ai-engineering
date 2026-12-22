"""Google Speech Recognition through the ``SpeechRecognition`` library."""

from __future__ import annotations

from typing import Any

from stt_app.audio.steps import to_pcm16
from stt_app.audio.types import AudioData
from stt_app.config import Settings
from stt_app.engines.base import SpeechEngine
from stt_app.errors import AudioTooLongError, TranscriptionError


class GoogleEngine(SpeechEngine):
    """Cloud engine: audio is sent to Google over the network."""

    name = "google"
    label = "Google Speech Recognition"
    module = "speech_recognition"
    is_local = False

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._settings = settings
        self._sr: Any = None
        self._recognizer: Any = None

    @property
    def model_name(self) -> str:
        return "google-web-speech"

    def _load(self) -> None:
        import speech_recognition

        self._sr = speech_recognition
        self._recognizer = speech_recognition.Recognizer()
        self._recognizer.operation_timeout = self._settings.google_timeout_seconds

    def _locale(self, language: str) -> str:
        configured = self._settings.google_language
        return configured if configured.split("-")[0] == language else language

    def _transcribe(self, audio: AudioData, language: str) -> str:
        limit = self._settings.google_max_seconds
        if audio.duration > limit:
            raise AudioTooLongError(f"Google recognition is limited to {limit:g} seconds here.")
        data = self._sr.AudioData(to_pcm16(audio.samples).tobytes(), audio.sample_rate, 2)
        key = self._settings.google_api_key
        try:
            text = self._recognizer.recognize_google(
                data,
                key=key.get_secret_value() if key else None,
                language=self._locale(language),
            )
        except self._sr.UnknownValueError:
            return ""  # no intelligible speech (same behaviour as the notebook)
        except (self._sr.RequestError, TimeoutError) as exc:
            raise TranscriptionError("The Google recognition request failed.") from exc
        return str(text)
