"""Create and look up the enabled engines."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from stt_app.config import Settings
from stt_app.engines.base import SpeechEngine
from stt_app.engines.faster_whisper import FasterWhisperEngine
from stt_app.engines.google import GoogleEngine
from stt_app.engines.openai_whisper import OpenAIWhisperEngine
from stt_app.errors import InvalidRequestError

FACTORIES: dict[str, Callable[[Settings], SpeechEngine]] = {
    GoogleEngine.name: GoogleEngine,
    OpenAIWhisperEngine.name: OpenAIWhisperEngine,
    FasterWhisperEngine.name: FasterWhisperEngine,
}


class EngineRegistry:
    """Holds one instance per engine so models are loaded only once."""

    def __init__(self, engines: Iterable[SpeechEngine]) -> None:
        self._engines = {engine.name: engine for engine in engines}

    @classmethod
    def from_settings(cls, settings: Settings) -> EngineRegistry:
        unknown = [name for name in settings.engine_names if name not in FACTORIES]
        if unknown:
            raise InvalidRequestError(f"Unknown engine(s) in configuration: {', '.join(unknown)}")
        return cls(FACTORIES[name](settings) for name in settings.engine_names)

    def get(self, name: str) -> SpeechEngine:
        if name not in self._engines:
            raise InvalidRequestError(
                f"Unknown or disabled engine '{name}'. Choose from: {', '.join(self._engines)}."
            )
        return self._engines[name]

    def all(self) -> list[SpeechEngine]:
        return list(self._engines.values())
