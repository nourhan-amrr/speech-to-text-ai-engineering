"""Composable preprocessing steps. Each takes and returns :class:`AudioData`.

``bandpass`` and ``peak_normalize`` reproduce the maths of the original notebook
(sections 5.1 and 5.3).
"""

from __future__ import annotations

from math import gcd

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, filtfilt, resample_poly

from stt_app.audio.types import AudioData
from stt_app.errors import InvalidAudioError

WHISPER_SAMPLE_RATE = 16_000


def downmix(audio: AudioData) -> AudioData:
    """Average channels to mono. Expects shape (frames,) or (frames, channels)."""
    if audio.samples.ndim == 1:
        return audio
    return AudioData(audio.samples.mean(axis=1).astype(np.float32), audio.sample_rate)


def validate(audio: AudioData) -> AudioData:
    """Reject empty audio and NaN or infinite values."""
    if audio.samples.size == 0:
        raise InvalidAudioError("The audio contains no samples.")
    if not np.isfinite(audio.samples).all():
        raise InvalidAudioError("The audio contains NaN or infinite values.")
    return audio


def peak_normalize(audio: AudioData) -> AudioData:
    """Scale so the loudest sample has magnitude 1. Silence is left unchanged."""
    peak = float(np.max(np.abs(audio.samples)))
    if peak == 0:
        return audio
    return AudioData((audio.samples / peak).astype(np.float32), audio.sample_rate)


def bandpass(
    audio: AudioData, low_hz: float = 100, high_hz: float = 7000, order: int = 4
) -> AudioData:
    """Zero-phase Butterworth band-pass. ``high_hz`` is clamped below Nyquist."""
    nyquist = audio.sample_rate / 2
    high = min(high_hz, nyquist * 0.99)
    if not 0 < low_hz < high:
        raise InvalidAudioError("Sample rate is too low for the band-pass filter.")
    b, a = butter(order, [low_hz / nyquist, high / nyquist], btype="band")
    # filtfilt needs more samples than its edge padding.
    if len(audio.samples) <= 3 * max(len(a), len(b)):
        raise InvalidAudioError("The audio is too short to filter.")
    return AudioData(filtfilt(b, a, audio.samples).astype(np.float32), audio.sample_rate)


def resample(audio: AudioData, target_rate: int = WHISPER_SAMPLE_RATE) -> AudioData:
    """Polyphase resampling to ``target_rate``."""
    if audio.sample_rate == target_rate:
        return audio
    divisor = gcd(audio.sample_rate, target_rate)
    samples = resample_poly(audio.samples, target_rate // divisor, audio.sample_rate // divisor)
    return AudioData(samples.astype(np.float32), target_rate)


def to_pcm16(samples: NDArray[np.float32]) -> NDArray[np.int16]:
    """Convert floats to 16-bit PCM, clipping out-of-range values."""
    return (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
