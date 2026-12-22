"""Run every engine and preprocessing preset over a set of samples."""

from __future__ import annotations

import logging
import os
import platform
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from stt_app.errors import STTError
from stt_app.evaluation.dataset import Sample
from stt_app.evaluation.metrics import error_rates, real_time_factor
from stt_app.services.transcription import TranscriptionService

logger = logging.getLogger(__name__)


@dataclass
class Record:
    """Outcome for one sample, engine and preset."""

    sample_id: str
    engine: str
    model: str
    preprocessing: str
    reference: str
    prediction: str | None = None
    audio_seconds: float | None = None
    inference_seconds: float | None = None
    error: str | None = None


def environment(service: TranscriptionService) -> dict[str, Any]:
    """Describe the run, since timings only compare on the same machine."""
    packages = {}
    for name in ("openai-whisper", "faster-whisper", "SpeechRecognition", "torch", "jiwer"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "not installed"
    settings = service.settings
    return {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "device": settings.device,
        "compute_type": settings.compute_type,
        "beam_size": settings.beam_size,
        "packages": packages,
    }


def run_benchmark(
    service: TranscriptionService,
    samples: Sequence[Sample],
    engines: Sequence[str],
    presets: Sequence[str],
) -> dict[str, Any]:
    """Failures are recorded and counted, never silently scored or dropped.

    Model loading is excluded from timings. Each local engine gets one untimed
    warm-up so that first-call initialisation does not distort the first sample.
    """
    records: list[Record] = []
    summaries: list[dict[str, Any]] = []
    for name in engines:
        engine = service.registry.get(name)
        load_error: str | None = None
        load_seconds = 0.0
        try:
            load_seconds = engine.load()
            if engine.is_local and samples:
                service.transcribe_file(samples[0].audio_path, engine=name)
        except STTError as exc:
            load_error = str(exc)
        for preset in presets:
            batch = []
            for sample in samples:
                record = Record(sample.sample_id, name, engine.model_name, preset, sample.reference)
                if load_error:
                    record.error = load_error
                else:
                    try:
                        result = service.transcribe_file(
                            sample.audio_path, engine=name, preprocessing=preset
                        )
                        record.prediction = result.text
                        record.audio_seconds = result.audio_seconds
                        record.inference_seconds = result.inference_seconds
                    except STTError as exc:
                        record.error = str(exc)
                        logger.warning("Sample %s failed on %s: %s", sample.sample_id, name, exc)
                batch.append(record)
            records.extend(batch)
            summaries.append(summarize(batch, name, engine.model_name, preset, load_seconds))
    return {
        "environment": environment(service),
        "samples": len(samples),
        "summary": summaries,
        "records": [asdict(record) for record in records],
    }


def summarize(
    records: Sequence[Record], engine: str, model: str, preset: str, load_seconds: float
) -> dict[str, Any]:
    """Aggregate successful records. RTF is total inference time over total audio time."""
    done = [r for r in records if r.error is None]
    summary: dict[str, Any] = {
        "engine": engine,
        "model": model,
        "preprocessing": preset,
        "evaluated": len(done),
        "failed": len(records) - len(done),
        "model_load_seconds": load_seconds,
        "wer": None,
        "cer": None,
        "inference_seconds": None,
        "rtf": None,
    }
    if done:
        rates = error_rates([r.reference for r in done], [r.prediction or "" for r in done])
        inference = sum(r.inference_seconds or 0 for r in done)
        summary.update(
            wer=rates.wer,
            cer=rates.cer,
            inference_seconds=inference,
            rtf=real_time_factor(inference, sum(r.audio_seconds or 0 for r in done)),
        )
    return summary
