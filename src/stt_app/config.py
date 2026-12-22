"""Settings, read from ``STT_*`` environment variables and an optional ``.env`` file."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. See ``.env.example`` for documentation."""

    model_config = SettingsConfigDict(env_prefix="STT_", env_file=".env", extra="ignore")

    enabled_engines: str = "google,whisper,faster_whisper"
    default_engine: str = "faster_whisper"
    default_preprocessing: str = "normalize"
    language: str = "en"

    whisper_model: str = "base"
    faster_whisper_model: str = "base"
    device: Literal["cpu", "cuda"] = "cpu"
    compute_type: str = "int8"
    beam_size: int = Field(default=5, ge=1, le=20)
    model_dir: str | None = None

    google_language: str = "en-US"
    google_api_key: SecretStr | None = None
    google_timeout_seconds: float = Field(default=30, gt=0)
    google_max_seconds: float = Field(default=60, gt=0)

    max_upload_mb: int = Field(default=25, ge=1)
    max_audio_seconds: float = Field(default=600, gt=0)
    max_concurrent_jobs: int = Field(default=1, ge=1)
    queue_timeout_seconds: float = Field(default=30, ge=0)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["text", "json"] = "text"

    @property
    def engine_names(self) -> list[str]:
        """Enabled engine names, in order."""
        return [name.strip() for name in self.enabled_engines.split(",") if name.strip()]

    @property
    def max_upload_bytes(self) -> int:
        """Upload limit in bytes."""
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
