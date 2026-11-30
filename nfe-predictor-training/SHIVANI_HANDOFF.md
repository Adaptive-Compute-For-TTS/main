# Shivani: shared CPU dataset and training handoff

Use **`feature/nfe-predictor-training`** for the shared data/setup and your own
model work. Rababb's new model, feature experiments and audio-quality analysis
are on **`rababb/feature/nfe-predictor-training`**. No merge into main is needed.

## Dataset to use

- [Latest versioned observations.training_v2.jsonl](datasets/patch_pilot_v1/review_updates/2026-11-30_csv7/observations.training_v2.jsonl)
- [Exact review CSV](datasets/patch_pilot_v1/review_updates/2026-11-30_csv7/human_review_evidence.csv), from `listening_reviews (7).csv`
- [Initial-testing protocol](datasets/patch_pilot_v1/review_updates/2026-11-30_csv7/quality_protocol.initial_testing.json)
- [Source/evidence hashes](datasets/patch_pilot_v1/review_updates/2026-11-30_csv7/manifest.json)

This adds 11 actual Pass reviews; the original CSV-5 snapshot remains unchanged
in `datasets/patch_pilot_v1/initial_handoff/`. The frozen v1.1 model on Rababb's
branch still uses that older 29-label snapshot. This new data snapshot has 40
known labels and is available for your own model experiments.

Exact protocol name: **`rababb-human-listening-initial-test-v1`**.
Its scope is user-authorized initial testing, not recorded final quality-team approval.

Collection is complete: 12 prompts, two seeds, three target positions and NFE
4/8/16/32 produced 288 measured observations. The GPU smoke and canonical
reference equivalence passed, with matching state/noise checks. All 240 unique
WAVs and all 288 comparisons were audited.

Listening review remains partial: **38 Pass, 2 Fail, 248 unknown** outcomes.
Forty-one rows have human reviews, including one explicit Unknown; 247 rows are
unreviewed. Eleven patch comparisons in two prompt families have known labels.
Unknowns remain masked. Automatic scores did not manufacture additional labels.

Dataset SHA-256:
`115ef94f2f843c02c7afbc2beafd1f3d6ef59fad0e153a3c1ff7381c4e3d9652`.
Review CSV SHA-256:
`93a98a0d76345124adddf380c9f2205c8ca1c1b447d4800babd198aab3733dcf`.

## Train on CPU without CUDA or Modal

Follow [CPU_SETUP.md](CPU_SETUP.md). Use Python 3.11 and the pinned CPU requirements.
Training does not require audio files, dots.tts, GPU inference or a payment method.
From `nfe-predictor-training/`, after creating the environment:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe scripts/train_partial_review_smoke.py --observations datasets/patch_pilot_v1/review_updates/2026-11-30_csv7/observations.training_v2.jsonl --output artifacts/shivani-csv7-smoke-new
```

On Apple Silicon macOS:

```bash
./.venv/bin/python -m pytest tests -q
./.venv/bin/python scripts/train_partial_review_smoke.py --observations datasets/patch_pilot_v1/review_updates/2026-11-30_csv7/observations.training_v2.jsonl --output artifacts/shivani-csv7-smoke-new
```

The command trains the existing six-input/nine-output MLP with shared features,
normalization, masked BCE and seeded loading. It saves actual weights and
preprocessing locally. Each output directory must be new. With only two reviewed
families, this is train-only testing; do not create artificial validation by
splitting patches of the same prompt across partitions. The full grouped training
pipeline needs broader reviewed family/failure coverage and an approved protocol.

The shared code's Windows CPU verification passed 194 tests, with zero failures
and three optional skips. Mac wheel compatibility was reviewed, not executed.
Cross-platform results may not be bit-for-bit identical.

## Rababb's completed engineering package and analysis

- [Model and research handoff](https://github.com/Adaptive-Compute-For-TTS/main/blob/rababb/feature/nfe-predictor-training/nfe-predictor-training/RABABB_HANDOFF.md)
- [Saved model package for Tony](https://github.com/Adaptive-Compute-For-TTS/main/tree/rababb/feature/nfe-predictor-training/nfe-predictor-training/model_artifacts/v1_1_candidate)
- [Waveform, spectral, pitch, ending and naturalness analysis](https://github.com/Adaptive-Compute-For-TTS/main/blob/rababb/feature/nfe-predictor-training/nfe-predictor-training/docs/audio_quality_analysis.md)

The frozen candidate uses 100 epochs and seed 42. It passed numerical export and
Tony adapter checks, but has not demonstrated reliable held-out failure detection.
Its quality gate is false and there is no validated NFE policy. The model branch
passed 237 CPU tests (five optional skips). These are engineering checks, not
perceptual-quality validation.

WER missed the two heard failures. Waveform and pretrained quality diagnostics
investigated both, but benign Pass recordings sometimes differed more than Fail
recordings. All automatic findings remain separate from human ground truth.

Original audio remains in Rababb's portable review package
`WATai_Patch_Pilot_Review_2026-11-29`, outside Git. You need that package for
independent listening or audio audits; it is unnecessary for the CPU training
command above. Final quality-protocol approval, broader independent reviewed
coverage and final model/policy validation remain outstanding.
