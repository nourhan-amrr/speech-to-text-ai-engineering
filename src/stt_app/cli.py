"""Command line interface: serve, transcribe, benchmark and notebook utilities."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from stt_app.audio import PRESETS
from stt_app.config import Settings, get_settings
from stt_app.engines import EngineRegistry
from stt_app.errors import STTError
from stt_app.evaluation.benchmark import run_benchmark
from stt_app.evaluation.dataset import load_manifest, load_voxcanvas
from stt_app.evaluation.notebook import baseline_report, extract_sample_audio
from stt_app.evaluation.report import to_markdown, write_report
from stt_app.logging_config import configure_logging
from stt_app.services.transcription import TranscriptionService

DEFAULT_NOTEBOOK = "notebooks/Speech_To_Text_Project.ipynb"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stt", description="Speech-to-Text tools")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="run the web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    transcribe = commands.add_parser("transcribe", help="transcribe one file")
    transcribe.add_argument("file")
    transcribe.add_argument("--engine")
    transcribe.add_argument("--preprocessing", choices=list(PRESETS))
    transcribe.add_argument("--language")

    bench = commands.add_parser("benchmark", help="compare engines")
    source = bench.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", help="CSV with audio_path,reference")
    source.add_argument("--voxcanvas", type=int, metavar="N", help="first N English samples")
    source.add_argument("--notebook-sample", action="store_true", help="the embedded clip")
    bench.add_argument("--engines", help="comma separated (default: all enabled)")
    bench.add_argument("--presets", default="normalize,bandpass_normalize")
    bench.add_argument("--output", default="results/latest")
    bench.add_argument("--notebook", default=DEFAULT_NOTEBOOK)

    baseline = commands.add_parser("baseline", help="re-score the notebook's saved outputs")
    baseline.add_argument("--notebook", default=DEFAULT_NOTEBOOK)
    return parser


def _service(settings: Settings) -> TranscriptionService:
    return TranscriptionService(settings, EngineRegistry.from_settings(settings))


def _benchmark(args: argparse.Namespace, settings: Settings) -> int:
    service = _service(settings)
    engines = args.engines.split(",") if args.engines else settings.engine_names
    with tempfile.TemporaryDirectory() as workdir:
        if args.manifest:
            samples = load_manifest(args.manifest)
        elif args.voxcanvas:
            samples = load_voxcanvas(workdir, args.voxcanvas)
        else:
            clip = Path(workdir) / "notebook_sample.wav"
            reference = extract_sample_audio(args.notebook, clip)
            manifest = Path(workdir) / "manifest.csv"
            escaped = reference.replace('"', '""')
            manifest.write_text(f'audio_path,reference\n{clip.name},"{escaped}"\n', "utf-8")
            samples = load_manifest(manifest)
        report = run_benchmark(service, samples, engines, args.presets.split(","))
    json_path, md_path = write_report(report, args.output)
    print(to_markdown(report))
    print(f"Saved {json_path} and {md_path}")
    # Non-zero exit when nothing at all could be measured.
    return 0 if any(row["evaluated"] for row in report["summary"]) else 1


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    try:
        if args.command == "serve":
            import uvicorn

            uvicorn.run("stt_app.api.app:create_app", factory=True, host=args.host, port=args.port)
        elif args.command == "transcribe":
            result = _service(settings).transcribe_file(
                args.file, args.engine, args.preprocessing, args.language
            )
            print(json.dumps({**asdict(result), "rtf": result.rtf}, indent=2, ensure_ascii=False))
        elif args.command == "baseline":
            print(json.dumps(baseline_report(args.notebook), indent=2))
        else:
            return _benchmark(args, settings)
    except (STTError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
