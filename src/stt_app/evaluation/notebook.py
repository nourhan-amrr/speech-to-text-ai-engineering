"""Read the original notebook's saved outputs, without executing it."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

from stt_app.errors import InvalidRequestError
from stt_app.evaluation.metrics import error_rates

_BLOCK = re.compile(
    r"Sample: (\d+)\nReference +: (.*?)\nNormalized only +: (.*?)\n"
    r"Normalized\+filter : (.*?)\n-{10,}",
    re.DOTALL,
)
_AUDIO = re.compile(r"data:audio/wav;base64,([A-Za-z0-9+/=]+)")


def _cells(path: str | Path) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = json.loads(Path(path).read_text(encoding="utf-8"))["cells"]
    return cells


def saved_transcripts(path: str | Path) -> list[tuple[str, str, str]]:
    """Return ``(reference, normalized, bandpass_normalized)`` from section 7.3."""
    for cell in _cells(path):
        text = "".join("".join(output.get("text", "")) for output in cell.get("outputs", []))
        matches = _BLOCK.findall(text)
        if matches:
            return [(ref, plain, filtered) for _, ref, plain, filtered in matches]
    raise InvalidRequestError("No saved transcripts found in the notebook.")


def baseline_report(path: str | Path) -> dict[str, Any]:
    """Recompute WER and CER from the saved Google transcripts."""
    rows = saved_transcripts(path)
    references = [row[0] for row in rows]
    results = []
    for column, preset in ((1, "normalize"), (2, "bandpass_normalize")):
        predictions = [row[column] for row in rows]
        for normalizer in ("notebook", "standard"):
            rates = error_rates(references, predictions, normalizer)
            results.append(
                {"preprocessing": preset, "normalizer": normalizer,
                 "wer": rates.wer, "cer": rates.cer}
            )  # fmt: skip
    return {"engine": "google", "samples": len(rows), "results": results}


def extract_sample_audio(path: str | Path, output: str | Path) -> str:
    """Save the first embedded recording and return its reference transcript.

    The notebook stores it as played by IPython (16-bit, peak-normalised).
    """
    for cell in _cells(path):
        for item in cell.get("outputs", []):
            match = _AUDIO.search("".join(item.get("data", {}).get("text/html", "")))
            if match:
                Path(output).write_bytes(base64.b64decode(match.group(1)))
                return saved_transcripts(path)[0][0]
    raise InvalidRequestError("No embedded audio found in the notebook.")
