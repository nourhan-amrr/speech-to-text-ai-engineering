"""Application errors. Each one carries a stable code and an HTTP status."""

from __future__ import annotations


class STTError(Exception):
    """Base class for expected, user-facing errors."""

    code = "internal_error"
    status_code = 500


class InvalidAudioError(STTError):
    """The audio is empty, corrupt or cannot be decoded."""

    code = "invalid_audio"
    status_code = 422


class UnsupportedFormatError(STTError):
    """The file extension is not supported."""

    code = "unsupported_format"
    status_code = 415


class AudioTooLongError(STTError):
    """The recording exceeds the configured duration limit."""

    code = "audio_too_long"
    status_code = 413


class UploadTooLargeError(STTError):
    """The upload exceeds the configured size limit."""

    code = "upload_too_large"
    status_code = 413


class InvalidRequestError(STTError):
    """Unknown engine, preprocessing preset or malformed parameter."""

    code = "invalid_request"
    status_code = 422


class EngineUnavailableError(STTError):
    """The engine is disabled, not installed or its model failed to load."""

    code = "engine_unavailable"
    status_code = 503


class TranscriptionError(STTError):
    """The engine failed while transcribing."""

    code = "transcription_failed"
    status_code = 502


class BusyError(STTError):
    """All inference slots are occupied."""

    code = "server_busy"
    status_code = 503
