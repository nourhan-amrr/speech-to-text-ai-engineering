"""Decode audio files to mono float32."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from stt_app.audio.steps import downmix
from stt_app.audio.types import AudioData
from stt_app.errors import AudioTooLongError, InvalidAudioError, UnsupportedFormatError

_SOUNDFILE_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}
# The demuxer is forced so ffmpeg never guesses a playlist format from untrusted content.
_FFMPEG_DEMUXERS = {".m4a": "mov", ".mp4": "mov", ".webm": "matroska", ".aac": "aac"}
SUPPORTED_EXTENSIONS = frozenset(_SOUNDFILE_EXTENSIONS | set(_FFMPEG_DEMUXERS))
_FFMPEG_RATE = 16_000
_FFMPEG_TIMEOUT = 120


def load_audio(path: str | Path, max_seconds: float | None = None) -> AudioData:
    """Decode ``path``; reject unsupported, corrupt, empty or over-long audio."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Unsupported file type '{suffix}'. Use one of: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )
    if not path.is_file():
        raise InvalidAudioError("Audio file not found.")
    if suffix in _SOUNDFILE_EXTENSIONS:
        audio = _load_soundfile(path, max_seconds)
    else:
        audio = _load_ffmpeg(path, _FFMPEG_DEMUXERS[suffix], max_seconds)
    if audio.samples.size == 0:
        raise InvalidAudioError("The audio contains no samples.")
    _check_length(audio.duration, max_seconds)
    return audio


def _check_length(duration: float, max_seconds: float | None) -> None:
    if max_seconds is not None and duration > max_seconds:
        raise AudioTooLongError(f"Audio is longer than the {max_seconds:g} second limit.")


def _load_soundfile(path: Path, max_seconds: float | None) -> AudioData:
    try:
        with sf.SoundFile(path) as handle:
            rate = handle.samplerate
            # Read at most one frame past the limit, so huge files are never fully decoded.
            frames = -1 if max_seconds is None else int(max_seconds * rate) + 1
            samples = handle.read(frames, dtype="float32", always_2d=False)
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise InvalidAudioError("Could not decode the audio file.") from exc
    return downmix(AudioData(samples, rate))


def _load_ffmpeg(path: Path, demuxer: str, max_seconds: float | None) -> AudioData:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise UnsupportedFormatError("This format needs ffmpeg, which is not installed.")
    limit = [] if max_seconds is None else ["-t", str(max_seconds + 1)]
    command = [
        ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
        "-f", demuxer, "-i", str(path.resolve()), *limit,
        "-vn", "-ac", "1", "-ar", str(_FFMPEG_RATE), "-f", "f32le", "pipe:1",
    ]  # fmt: skip
    try:
        result = subprocess.run(command, capture_output=True, check=True, timeout=_FFMPEG_TIMEOUT)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise InvalidAudioError("Could not decode the audio file.") from exc
    return AudioData(np.frombuffer(result.stdout, dtype=np.float32).copy(), _FFMPEG_RATE)
