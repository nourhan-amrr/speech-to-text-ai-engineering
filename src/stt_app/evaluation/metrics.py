"""WER, CER and Real-Time Factor."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import jiwer

from stt_app.errors import InvalidRequestError
from stt_app.evaluation.text import NORMALIZERS


@dataclass(frozen=True)
class ErrorRates:
    """Corpus-level rates as fractions (0.1 = 10%). May exceed 1."""

    wer: float
    cer: float


def error_rates(
    references: Sequence[str], predictions: Sequence[str], normalizer: str = "standard"
) -> ErrorRates:
    """Score predictions against references, pooling errors over the whole corpus."""
    if len(references) != len(predictions) or not references:
        raise InvalidRequestError("References and predictions must be equal, non-empty lists.")
    normalize = NORMALIZERS[normalizer]
    refs = [normalize(text) for text in references]
    hyps = [normalize(text) for text in predictions]
    if not all(ref.strip() for ref in refs):
        raise InvalidRequestError("A reference transcript is empty after normalisation.")
    return ErrorRates(wer=jiwer.wer(refs, hyps), cer=jiwer.cer(refs, hyps))


def real_time_factor(inference_seconds: float, audio_seconds: float) -> float:
    """Below 1.0 means faster than real time."""
    if audio_seconds <= 0:
        raise ValueError("audio_seconds must be positive")
    return inference_seconds / audio_seconds
