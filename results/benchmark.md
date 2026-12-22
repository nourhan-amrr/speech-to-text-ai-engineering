# Benchmark: 20 English VoxCanvas clips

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

Text is scored with the "standard" normalisation. Values are copied from the run's log.
Reproduce with `stt benchmark --voxcanvas 20`.
