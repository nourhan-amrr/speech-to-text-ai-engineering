import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, filtfilt

from conftest import tone
from stt_app.audio import AudioData, build_pipeline, load_audio, steps
from stt_app.errors import (
    AudioTooLongError,
    InvalidAudioError,
    InvalidRequestError,
    UnsupportedFormatError,
)


def test_bandpass_normalize_matches_notebook_code() -> None:
    rate = 32_000
    signal = np.random.default_rng(0).uniform(-0.7, 0.7, rate).astype(np.float32)
    # Verbatim maths from notebook sections 5.3 / 7.3.
    b, a = butter(4, [100 / (rate / 2), 7000 / (rate / 2)], btype="band")
    expected = filtfilt(b, a, signal)
    expected = expected / np.max(np.abs(expected))
    actual = build_pipeline("bandpass_normalize")(AudioData(signal, rate))
    np.testing.assert_allclose(actual.samples, expected, atol=1e-6)


def test_normalize_peaks_at_one_and_ignores_silence() -> None:
    assert np.abs(steps.peak_normalize(AudioData(tone(), 16_000)).samples).max() == 1.0
    silent = AudioData(np.zeros(100, np.float32), 16_000)
    assert not steps.peak_normalize(silent).samples.any()


def test_bandpass_clamps_for_low_sample_rates() -> None:
    assert len(steps.bandpass(AudioData(tone(8000), 8000)).samples) == 8000


@pytest.mark.parametrize("samples", [np.array([], np.float32), np.array([np.nan], np.float32)])
def test_invalid_samples_rejected(samples: np.ndarray) -> None:
    with pytest.raises(InvalidAudioError):
        build_pipeline("none")(AudioData(samples, 16_000))


def test_too_short_to_filter() -> None:
    with pytest.raises(InvalidAudioError):
        steps.bandpass(AudioData(tone()[:10], 16_000))


def test_unknown_preset() -> None:
    with pytest.raises(InvalidRequestError):
        build_pipeline("nope")


def test_resample_and_pcm() -> None:
    assert len(steps.resample(AudioData(tone(32_000), 32_000)).samples) == 16_000
    assert steps.to_pcm16(np.array([2.0, -2.0], np.float32)).tolist() == [32767, -32767]


def test_load_downmixes_stereo(tmp_path) -> None:
    path = tmp_path / "stereo.wav"
    sf.write(path, np.stack([tone(), tone()], axis=1), 16_000)
    assert load_audio(path).samples.shape == (16_000,)


def test_load_rejects_bad_inputs(tmp_path, wav) -> None:
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "bad.wav").write_bytes(b"not audio")
    with pytest.raises(UnsupportedFormatError):
        load_audio(tmp_path / "a.txt")
    with pytest.raises(InvalidAudioError):
        load_audio(tmp_path / "bad.wav")
    with pytest.raises(InvalidAudioError):
        load_audio(tmp_path / "missing.wav")
    with pytest.raises(AudioTooLongError):
        load_audio(wav, max_seconds=0.5)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
@pytest.mark.parametrize("extension", ["m4a", "mp4", "webm", "aac"])
def test_load_ffmpeg_formats(tmp_path, wav, extension: str) -> None:
    target = tmp_path / f"clip.{extension}"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), str(target)], check=True)
    assert 0.9 < load_audio(target).duration < 1.2
    with pytest.raises(AudioTooLongError):
        load_audio(target, max_seconds=0.5)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_playlist_disguised_as_media_is_rejected(tmp_path, wav) -> None:
    path = tmp_path / "evil.m4a"
    path.write_text(f"ffconcat version 1.0\nfile '{wav}'\n")
    with pytest.raises(InvalidAudioError):
        load_audio(path)
