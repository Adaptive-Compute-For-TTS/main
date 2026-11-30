# Audio quality beyond WER

All 240 original WAVs in the 288-observation pilot were evaluated on Windows CPU.
The source remains **27 human Pass, 2 human Fail, 259 unknown** outcomes under
`rababb-human-listening-initial-test-v1`. None of these analyses changed a label.
These results investigate the reported weird sound and bad ending; they do not
constitute a final perceptual-quality benchmark.

## What was measured

- Waveform peak, clipping, RMS, sample jumps, low-energy runs, spectral flatness,
  high-frequency energy and spectral flux.
- Log-mel spectra and pYIN pitch/voicing contours. Content was aligned with DTW
  before comparing spectra, voiced pitch and the final 400 ms. The target patch
  and surrounding context were measured separately. Relaxed alignments are flagged.
- Pretrained NISQA-TTS naturalness scores for each full utterance, compared with
  its paired reference. The auxiliary multidimensional NISQA scores include
  quality, noise, coloration, discontinuity and loudness; that model was trained
  on transmitted speech, so its TTS outputs are domain-shifted evidence.

The method uses [librosa's pYIN](https://librosa.org/doc/0.11.0/generated/librosa.pyin.html)
and the [official NISQA models](https://github.com/gabrielmittag/NISQA).
Neither pitch difference nor a naturalness score can decide whether intonation
is correct for the sentence. Benign prosody differences can be large, pitch
tracking can fail, and time alignment can hide timing errors.

These are **post-generation evaluation outputs**. The six-input predictor and
its feature extractor do not receive waveforms or these scores before generation.
Actual hidden TTS states have not been collected as predictor features.

## What happened in the two heard failures

Both are p001, seed 43, target patch 0; both passed the original WER/CER screen.
All values below were computed from the original, hash-verified WAVs.

| Human note | Target NFE | Reference / candidate TTS naturalness | Reference / candidate auxiliary quality | Aligned full / ending log-mel difference |
| --- | --- | --- | --- | --- |
| Weird sound | 8 | 3.372 / 2.922 | 4.784 / 4.859 | 8.134 / 5.699 dB |
| Bad ending | 16 | 3.372 / 3.439 | 4.784 / 4.511 | 2.767 / 4.158 dB |

The first failure had a naturalness drop of about 0.45 points, while the auxiliary
quality score improved. The second had a slightly higher naturalness score but
lower auxiliary quality. No single score consistently caught both defects.
The first pitch comparison had only five confident paired steps; that sparse
pitch evidence must not be treated as a reliable intonation verdict.

![Paired waveform, spectral, pitch and ending analysis for the weird sound](figures/audio_quality_csv5/p001_seed43_patch0_nfe8.png)

![Paired waveform, spectral, pitch and ending analysis for the bad ending](figures/audio_quality_csv5/p001_seed43_patch0_nfe16.png)

The plots share waveform/energy scales and log-mel color scales across each pair.
Orange marks the changed target patch; red marks the ending window. They show
measured differences and the actual human notes, not an assistant listening review.

## Do these metrics separate the actual reviews?

The following AUROC values are **post-hoc descriptive rankings**, with higher
diagnostic error ranked as more likely to be a failure. Fixed-32 self-comparisons
are excluded so trivial identical-audio controls do not inflate the ranking.
Unknown outcomes are excluded from quality evaluation, not counted as successes.

| Diagnostic | Descriptive failure-ranking AUROC | Reviewed non-control outcomes scored |
| --- | --- | --- |
| Paired TTS naturalness drop | 0.550 | 22 |
| Paired auxiliary quality drop | 0.500 | 22 |
| Paired auxiliary discontinuity drop | 0.450 | 22 |
| Aligned full log-mel difference | 0.775 | 22 |
| Aligned ending log-mel difference | 0.725 | 22 |
| Aligned pitch-error p95 | 0.684 | 21 |

There are only **two failures, in one shared context**, among 20 reviewed
non-control passes. These are not independent final-validation results or a
calibrated threshold. Selecting the best metric from this table is itself
post-hoc; its ranking must be tested on new independent reviews. A missing
confident pitch estimate stays missing rather than becoming zero error.

![Automatic diagnostics versus actual non-control listening outcomes](figures/audio_quality_csv5/diagnostics_vs_human_reviews.png)

Some human Pass recordings have larger spectral/pitch differences or naturalness
drops than the Fail recordings. Automatically converting those differences into
Pass/Fail labels would contradict the actual reviews. The published diagnostics
therefore leave all 259 unknown outcomes unchanged. An optional diagnostic queue
ranks unknown candidates for inspection; it is not a label file.

All 72 fixed-32 self-comparisons had exactly zero aligned log-mel error, an
identity check on the audio mapping and comparison implementation.

## Quality failures versus compute

| Target NFE | Human Pass / Fail / Unknown | Full-utterance emitted-NFE saving across the 72 interventions |
| --- | --- | --- |
| 4 | 9 / 0 / 63 | 3.421% |
| 8 | 6 / 1 / 65 | 3.568% |
| 16 | 5 / 1 / 66 | 2.590% |
| 32 | 7 / 0 / 65 | 0.000% |

These are actual summed evaluation counts, including downstream length changes,
for isolated target-patch changes. They are not controlled GPU wall-clock
speedups or evidence for chaining adaptive choices. Sparse human coverage does
not establish the full pilot's quality failure rate. Details are in the
[initial experiment report](partial_review_experiments.md).

## Reproduce in a separate CPU quality environment

The small training `.venv` and `requirements-cpu.txt` are unchanged. The optional
quality environment has its own [pinned requirements](../requirements-quality.txt).
No dots.tts, CUDA or paid service is needed. The original portable review/audio
package is required and is not included in Git.

From `nfe-predictor-training/`, Windows PowerShell:

```powershell
py -3.11 -m venv .venv-quality
.\.venv-quality\Scripts\python.exe -m pip install -r requirements-quality.txt
git clone https://github.com/gabrielmittag/NISQA.git artifacts/NISQA
git -C artifacts/NISQA checkout fe84f0f252abec382b24367d5b22498a7ce34dbb
.\.venv-quality\Scripts\python.exe -m quality_audit.nisqa --observations datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl --audio-root "PATH_TO_REVIEW_FOLDER" --nisqa-source artifacts/NISQA --output artifacts/quality-new/nisqa
.\.venv-quality\Scripts\python.exe -m quality_audit.run_waveforms --observations datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl --audio-root "PATH_TO_REVIEW_FOLDER" --output artifacts/quality-new/waveforms
.\.venv-quality\Scripts\python.exe -m quality_audit.summarize --observations datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl --audio-root "PATH_TO_REVIEW_FOLDER" --nisqa-scores artifacts/quality-new/nisqa/scores.json --waveforms artifacts/quality-new/waveforms --output artifacts/quality-new/report
```

On macOS use `python3.11 -m venv .venv-quality` and
`./.venv-quality/bin/python`. The 19 compiled-package wheel requirements were
reviewed against CPython 3.11/macOS 14 ARM64; all had compatible wheels.
**No Mac execution was performed.** Full details are in the
[wheel metadata review](results/audio_quality_mac_wheel_review.json).

Scoring inputs are hashed before and after inference. Waveform analysis verifies
original float32 sample hashes; its cache is bound to source data, code and
configuration and can resume the same run. NISQA runs are immutable. Source code
and weights are pinned and checked; upstream inference was used without patches.

NISQA source code is MIT-licensed; its model weights are
[CC BY-NC-SA 4.0](https://github.com/gabrielmittag/NISQA/blob/fe84f0f252abec382b24367d5b22498a7ce34dbb/weights/LICENSE_model_weights).
They were used only for offline research evaluation, not shipped in the predictor
or used as a second predictor training framework. Attribute Mittag et al.'s
[NISQA research](https://arxiv.org/abs/2104.09494) when using the scorer.

Machine-readable evidence: [summary and provenance](results/paired_audio_quality_csv5.json),
[all 288 paired diagnostic records](results/paired_audio_quality_csv5_diagnostics.jsonl).
