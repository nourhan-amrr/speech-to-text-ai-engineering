from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from stt_app.api.app import create_app
from stt_app.audio.types import AudioData
from stt_app.config import Settings
from stt_app.engines import EngineRegistry, SpeechEngine
from stt_app.services.transcription import TranscriptionService

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "Speech_To_Text_Project.ipynb"


class FakeEngine(SpeechEngine):
    """Stands in for a model so tests need no weights or network."""

    name = "fake"
    label = "Fake engine"
    module = "json"

    def __init__(self, text: str = "hello world", error: Exception | None = None) -> None:
        super().__init__()
        self.text, self.error = text, error
        self.loads = 0

    @property
    def model_name(self) -> str:
        return "fake-model"

    def _load(self) -> None:
        self.loads += 1

    def _transcribe(self, audio: AudioData, language: str) -> str:
        if self.error:
            raise self.error
        return self.text


def tone(rate: int = 16_000, seconds: float = 1.0, amplitude: float = 0.5) -> np.ndarray:
    time = np.arange(int(rate * seconds)) / rate
    return (amplitude * np.sin(2 * np.pi * 440 * time)).astype(np.float32)


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, default_engine="fake", max_upload_mb=1, max_audio_seconds=5)


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def service(settings: Settings, engine: FakeEngine) -> TranscriptionService:
    return TranscriptionService(settings, EngineRegistry([engine]))


@pytest.fixture
def client(settings: Settings, engine: FakeEngine) -> Iterator[TestClient]:
    with TestClient(create_app(settings, EngineRegistry([engine]))) as test_client:
        yield test_client


@pytest.fixture
def wav(tmp_path: Path) -> Path:
    path = tmp_path / "tone.wav"
    sf.write(path, tone(), 16_000)
    return path
