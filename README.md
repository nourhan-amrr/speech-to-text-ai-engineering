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

### Google baseline (from the original notebook)

20 English clips from VoxCanvas, re-scored from the transcripts saved in the notebook:

| Preprocessing | WER (notebook method) | CER (notebook method) | WER (standard) | CER (standard) |
|---|---|---|---|---|
| normalize | 15.55% | 10.98% | 14.30% | 10.84% |
| bandpass_normalize | 16.47% | 12.10% | 15.22% | 11.96% |

The band-pass filter did not help on this small sample, so `normalize` is the default.
Details: [`results/notebook_baseline.md`](results/notebook_baseline.md).

### Not yet measured

**There are no Whisper or Faster-Whisper accuracy or speed results yet, and no timing results
for Google.** The environment used to build this project could not reach the model hosts or
Google's endpoint. See [Benchmarking](#benchmarking) to produce them.

| Check | Status |
|---|---|
| Automated tests, ruff, mypy (Python 3.13) | Passed |
| Whisper and Faster-Whisper adapters on random-weight models | Run; not an accuracy test |
| Google adapter with the network call stubbed | Passed |
| Web page in headless Chromium, desktop and 360px, fake engine | Passed |
| Transcription with real pretrained models or the live Google service | **Not verified** |
| Docker image build and container run | **Not verified** |
| GitHub Actions workflows | **Not run** |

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
