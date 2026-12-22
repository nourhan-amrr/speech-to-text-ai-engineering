# Speech-to-Text AI Engineering

A speech-to-text web application that compares **Google Speech Recognition**, **OpenAI Whisper**
and **Faster-Whisper** (pretrained models, no fine-tuning). It grew out of a university notebook,
kept unchanged in [`notebooks/`](notebooks/Speech_To_Text_Project.ipynb).

## Features

- Three engines behind one interface, loaded lazily
- Modular preprocessing: downmix, validation, band-pass filter, peak normalisation, resampling
- Benchmarking with WER, CER, inference time and Real-Time Factor
- FastAPI upload API and a responsive web page
- Configuration through environment variables, structured errors, request-ID logging
- Docker and Compose files, GitHub Actions workflows, automated tests

## Results and verification status

### Benchmark: 20 English VoxCanvas clips

Run on 2026-12-22 in [GitHub Actions](https://github.com/nourhan-amrr/speech-to-text-ai-engineering/actions/runs/50944516190): Linux, 2 CPUs, no GPU, beam size 5,
openai-whisper 20250625, faster-whisper 1.2.1, torch 2.16.0 (CPU), SpeechRecognition 3.18.0.

| Engine | Model | Preprocessing | OK / failed | WER | CER | Inference (s) | RTF |
|---|---|---|---|---|---|---|---|
| Google | web speech | normalize | 20 / 0 | 14.96% | 11.81% | 36.25 | 0.147 |
| Google | web speech | bandpass_normalize | 20 / 0 | 15.09% | 11.91% | 37.81 | 0.153 |
| OpenAI Whisper | base | normalize | 20 / 0 | 3.81% | 2.51% | 155.99 | 0.633 |
| OpenAI Whisper | base | bandpass_normalize | 20 / 0 | 3.41% | 2.36% | 153.89 | 0.624 |
| Faster-Whisper | base (int8) | normalize | 20 / 0 | 2.49% | 1.70% | 36.64 | 0.149 |
| Faster-Whisper | base (int8) | bandpass_normalize | 20 / 0 | 3.41% | 2.30% | 37.20 | 0.151 |

- Faster-Whisper with `normalize` had the lowest WER and CER, and was about 4.3 times faster than
  OpenAI Whisper on this CPU.
- The band-pass filter helped OpenAI Whisper slightly, hurt Faster-Whisper and barely changed Google,
  so `normalize` stays the default.
- This is 20 clips and one timing run. Small WER gaps are not conclusive. Google's time includes
  the network.

### Google baseline (from the original notebook)

20 English clips from VoxCanvas, re-scored from the transcripts saved in the notebook:

| Preprocessing | WER (notebook method) | CER (notebook method) | WER (standard) | CER (standard) |
|---|---|---|---|---|
| normalize | 15.55% | 10.98% | 14.30% | 10.84% |
| bandpass_normalize | 16.47% | 12.10% | 15.22% | 11.96% |

The live Google run above differs slightly from these saved transcripts.
Details: [`results/notebook_baseline.md`](results/notebook_baseline.md).

| Check | Status |
|---|---|
| Automated tests, ruff, mypy on Python 3.11 and 3.12 (CI) | Passed |
| Docker image build and `/health` check of the container (CI) | Passed |
| All three engines transcribing real audio (benchmark workflow) | Passed |
| Web page in headless Chromium, desktop and 360px, fake engine | Passed |
| Web page or Docker container transcribing with real models | **Not verified** |
| GPU (`cuda`) | **Not verified** |

## Quick start

Requires Python 3.11+ and, for M4A, MP4, WebM and AAC files, `ffmpeg`.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[engines,dev]"
stt serve                            # http://127.0.0.1:8000
```

The first use of a local model downloads its weights. To install one engine only, use
`".[google]"`, `".[whisper]"` or `".[faster-whisper]"`.

### Docker

```bash
docker compose up --build            # http://127.0.0.1:8000
```

## Command line

```bash
stt transcribe recording.wav --engine faster_whisper
stt baseline                          # re-score the notebook's saved outputs
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/api/options` | Engines, presets and limits |
| POST | `/api/transcribe` | Multipart upload |
| GET | `/docs` | Interactive OpenAPI page |

```bash
curl -F file=@recording.wav -F engine=faster_whisper \
     -F "reference=optional correct text" http://127.0.0.1:8000/api/transcribe
```

The response holds the text, timings and `rtf`, plus `wer` and `cer` when a reference is sent.
Errors look like `{"error": {"code": "...", "message": "...", "request_id": "..."}}`.

## Benchmarking

```bash
pip install -e ".[engines,benchmark]"
stt benchmark --voxcanvas 20                     # the notebook's subset
stt benchmark --manifest my_data.csv             # columns: audio_path,reference
stt benchmark --notebook-sample                  # quick check on one clip
```

This writes `results/latest/benchmark.json` and `benchmark.md`. The **Benchmark** workflow in
GitHub Actions does the same and uploads the files. In Google Colab, upload the project and run
the first two commands (prefixed with `!`) from its folder.

- WER and CER are pooled over all successful clips. Failures are counted, not scored.
- Inference time excludes model loading; local engines get one untimed warm-up.
- `RTF = total inference time / total audio time`. Below 1 is faster than real time.
- Google's time includes the network, so it is not a like-for-like speed comparison.
- Compare timings only between runs on the same hardware.

## Configuration

Copy [`.env.example`](.env.example) to `.env`. It documents every `STT_*` setting.

## Architecture

```text
src/stt_app/
  api/          HTTP layer (FastAPI)
  services/     transcription use case
  engines/      one adapter per recogniser, plus a registry
  audio/        decoding and preprocessing steps
  evaluation/   metrics, datasets, benchmark, reports
  static/       web page
  config.py  errors.py  logging_config.py  cli.py
```

The API and CLI call the service, which uses the audio pipeline and an engine. To add an engine,
subclass `SpeechEngine` and register it in `engines/registry.py`.

## Development

```bash
pip install -e ".[engines,benchmark,dev]" transformers
ruff check . && ruff format --check . && mypy && pytest --cov=stt_app
```

## Security, privacy and limitations

- **No authentication or rate limiting.** Keep it local, or put it behind a proxy that adds both.
- Selecting Google sends the audio to Google. Its built-in test key is not for production use.
- Uploads are deleted after each request. Transcripts and file names are not logged.
- Google requests are capped at 60 seconds by default; long audio is not chunked.
- No streaming, microphone recording, speaker diarisation or timestamps.
- A running transcription cannot be cancelled.

## Notes on the original notebook

- Its conclusion mentions five recordings; the code and outputs evaluate 20.
- Its cleaning function joins hyphenated words, which raises WER slightly.
- It contains embedded audio from the [VoxCanvas](https://huggingface.co/datasets/zkniu/VoxCanvas)
  dataset. Check the dataset's terms before redistributing it.
