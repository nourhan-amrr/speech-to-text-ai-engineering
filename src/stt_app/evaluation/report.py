"""Write benchmark results as JSON and Markdown."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}%"


def _number(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def to_markdown(report: dict[str, Any]) -> str:
    env = report["environment"]
    lines = [
        "# Benchmark results",
        "",
        f"Run {env['timestamp']} on {env['platform']} ({env['cpu_count']} CPUs, {env['device']}). "
        f"Samples: {report['samples']}.",
        "",
        "| Engine | Model | Preprocessing | OK / failed | WER | CER | Inference (s) | RTF |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        lines.append(
            f"| {row['engine']} | {row['model']} | {row['preprocessing']} | "
            f"{row['evaluated']} / {row['failed']} | {_percent(row['wer'])} | "
            f"{_percent(row['cer'])} | {_number(row['inference_seconds'])} | "
            f"{_number(row['rtf'], 3)} |"
        )
    lines += [
        "",
        "Rows with failures cover different samples, so compare them with care. "
        "Google timings include network latency.",
        "",
    ]
    return "\n".join(lines)


def write_report(report: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path, md_path = output / "benchmark.json", output / "benchmark.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")
    return json_path, md_path
