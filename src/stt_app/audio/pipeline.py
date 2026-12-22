"""Named preprocessing pipelines built from the steps."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from stt_app.audio import steps
from stt_app.audio.types import AudioData
from stt_app.errors import InvalidRequestError

Step = Callable[[AudioData], AudioData]

PRESETS: dict[str, tuple[Step, ...]] = {
    "none": (),
    "normalize": (steps.peak_normalize,),
    "bandpass_normalize": (steps.bandpass, steps.peak_normalize),
}


class Pipeline:
    """Run downmix and validation, then each configured step in order."""

    def __init__(self, preprocessing: Sequence[Step] = ()) -> None:
        self.steps: tuple[Step, ...] = (steps.downmix, steps.validate, *preprocessing)

    def __call__(self, audio: AudioData) -> AudioData:
        for step in self.steps:
            audio = step(audio)
        return audio


def build_pipeline(preset: str) -> Pipeline:
    """Return the pipeline called ``preset``."""
    if preset not in PRESETS:
        raise InvalidRequestError(
            f"Unknown preprocessing '{preset}'. Choose from: {', '.join(PRESETS)}."
        )
    return Pipeline(PRESETS[preset])
