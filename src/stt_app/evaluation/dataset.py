"""Benchmark sample sources: a CSV manifest or the notebook's VoxCanvas subset."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from stt_app.errors import InvalidRequestError


@dataclass(frozen=True)
class Sample:
    sample_id: str
    audio_path: Path
    reference: str


def load_manifest(path: str | Path) -> list[Sample]:
    """Read a CSV with ``audio_path,reference`` columns; paths are relative to the CSV."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"audio_path", "reference"} <= set(rows[0]):
        raise InvalidRequestError("Manifest needs 'audio_path' and 'reference' columns.")
    return [
        Sample(str(index), path.parent / row["audio_path"], row["reference"])
        for index, row in enumerate(rows, start=1)
    ]


def load_voxcanvas(output_dir: str | Path, limit: int = 20) -> list[Sample]:
    """Stream the first ``limit`` English recordings, as section 3 of the notebook does."""
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise InvalidRequestError("Install the dataset extra: pip install '.[benchmark]'") from exc

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("zkniu/VoxCanvas", "mini", split="train", streaming=True)
    # Drop the other audio column, or `datasets` tries to decode it (and needs torchcodec).
    dataset = dataset.select_columns(["language", "original_text", "original_audio"])
    dataset = dataset.cast_column("original_audio", Audio(decode=False))  # decode with soundfile
    english = dataset.filter(lambda row: row["language"] == "en")

    samples = []
    for index, row in enumerate(english.take(limit), start=1):
        source = row["original_audio"]
        payload = io.BytesIO(source["bytes"]) if source.get("bytes") else source["path"]
        audio, rate = sf.read(payload, dtype="float32")
        target = output / f"sample_{index:03d}.wav"
        sf.write(target, audio, rate, subtype="FLOAT")
        samples.append(Sample(str(index), target, row["original_text"]))
    return samples
