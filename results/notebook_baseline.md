# Google baseline, re-scored from the original notebook

Source: the transcripts saved in the notebook's section 7.3 outputs (20 English VoxCanvas clips).
No audio was re-sent to Google. Reproduce with `stt baseline`.

| Preprocessing | Text normalisation | WER | CER |
|---|---|---|---|
| normalize | notebook (original) | 15.55% | 10.98% |
| bandpass_normalize | notebook (original) | 16.47% | 12.10% |
| normalize | standard | 14.30% | 10.84% |
| bandpass_normalize | standard | 15.22% | 11.96% |

The original WER values are reproduced exactly. CER is new. "Standard" splits hyphenated words,
so "face-to-face" is no longer counted as three word errors. It changes the scoring only, not
the transcripts.
