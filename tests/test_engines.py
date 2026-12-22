import io
import sys
import types

import pytest

from conftest import FakeEngine, tone
from stt_app.audio.types import AudioData
from stt_app.config import Settings
from stt_app.engines import EngineRegistry
from stt_app.engines.faster_whisper import FasterWhisperEngine
from stt_app.engines.google import GoogleEngine
from stt_app.engines.openai_whisper import OpenAIWhisperEngine
from stt_app.errors import (
    AudioTooLongError,
    EngineUnavailableError,
    InvalidRequestError,
    TranscriptionError,
)

AUDIO = AudioData(tone(32_000), 32_000)


def settings(**values) -> Settings:
    return Settings(_env_file=None, **values)


def test_registry() -> None:
    registry = EngineRegistry.from_settings(settings())
    assert [e.name for e in registry.all()] == ["google", "whisper", "faster_whisper"]
    with pytest.raises(InvalidRequestError):
        registry.get("other")
    with pytest.raises(InvalidRequestError):
        EngineRegistry.from_settings(settings(enabled_engines="bogus"))


def test_model_loads_once() -> None:
    engine = FakeEngine()
    engine.transcribe(AUDIO, "en")
    engine.transcribe(AUDIO, "en")
    assert engine.loads == 1


def test_library_errors_are_wrapped() -> None:
    with pytest.raises(TranscriptionError):
        FakeEngine(error=RuntimeError("boom")).transcribe(AUDIO, "en")


def test_missing_library(monkeypatch) -> None:
    engine = FakeEngine()
    monkeypatch.setattr(engine, "module", "not_a_real_module")
    with pytest.raises(EngineUnavailableError):
        engine.load()


def test_google_sends_pcm_and_locale(monkeypatch) -> None:
    speech = pytest.importorskip("speech_recognition")
    seen = {}

    def fake(self, data, key=None, language="en-US"):
        seen.update(rate=data.sample_rate, width=data.sample_width, language=language)
        return "hi"

    monkeypatch.setattr(speech.Recognizer, "recognize_google", fake, raising=False)
    assert GoogleEngine(settings()).transcribe(AUDIO, "en") == "hi"
    assert seen == {"rate": 32_000, "width": 2, "language": "en-US"}


def test_google_error_handling(monkeypatch) -> None:
    speech = pytest.importorskip("speech_recognition")

    def raiser(error):
        def fake(self, *args, **kwargs):
            raise error

        return fake

    engine = GoogleEngine(settings(google_max_seconds=60))
    monkeypatch.setattr(
        speech.Recognizer, "recognize_google", raiser(speech.UnknownValueError()), raising=False
    )
    assert engine.transcribe(AUDIO, "en") == ""
    monkeypatch.setattr(
        speech.Recognizer, "recognize_google", raiser(speech.RequestError("x")), raising=False
    )
    with pytest.raises(TranscriptionError):
        engine.transcribe(AUDIO, "en")
    with pytest.raises(AudioTooLongError):
        GoogleEngine(settings(google_max_seconds=0.5)).transcribe(AUDIO, "en")


def test_whisper_adapter(monkeypatch) -> None:
    calls = {}

    class Model:
        def transcribe(self, audio, **options):
            calls.update(options, length=len(audio))
            return {"text": " hello "}

    fake = types.SimpleNamespace(load_model=lambda *a, **k: Model())
    monkeypatch.setitem(sys.modules, "whisper", fake)
    engine = OpenAIWhisperEngine(settings())
    monkeypatch.setattr(engine, "is_installed", lambda: True)
    assert engine.transcribe(AUDIO, "en") == "hello"
    assert calls == {"language": "en", "beam_size": 5, "fp16": False, "length": 16_000}


def test_faster_whisper_adapter(monkeypatch) -> None:
    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio, **options):
            segments = (types.SimpleNamespace(text=t) for t in [" hello", " there"])
            return segments, None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))
    engine = FasterWhisperEngine(settings())
    monkeypatch.setattr(engine, "is_installed", lambda: True)
    assert engine.transcribe(AUDIO, "en") == "hello there"


def test_model_load_failure_is_reported(monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setitem(sys.modules, "whisper", types.SimpleNamespace(load_model=fail))
    engine = OpenAIWhisperEngine(settings())
    monkeypatch.setattr(engine, "is_installed", lambda: True)
    with pytest.raises(EngineUnavailableError):
        engine.load()


def test_google_parses_a_real_library_response(monkeypatch) -> None:
    """Only the network call is replaced; request building and parsing are the library's own."""
    pytest.importorskip("speech_recognition")
    from speech_recognition.recognizers import google

    body = b'{"result":[]}\n{"result":[{"alternative":[{"transcript":"learn them fast"}]}]}\n'
    monkeypatch.setattr(google, "urlopen", lambda *a, **k: io.BytesIO(body))
    assert GoogleEngine(settings()).transcribe(AUDIO, "en") == "learn them fast"
