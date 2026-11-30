# Shivani: shared CPU dataset and training handoff

Use **`feature/nfe-predictor-training`** for the shared data/setup and your own
model work. Rababb's new model, feature experiments and audio-quality analysis
are on **`rababb/feature/nfe-predictor-training`**. No merge into main is needed.

## Dataset to use

- [Latest versioned observations.training_v2.jsonl](datasets/patch_pilot_v1/review_updates/2026-11-30_csv9/observations.training_v2.jsonl)
- [Exact review CSV](datasets/patch_pilot_v1/review_updates/2026-11-30_csv9/human_review_evidence.csv), from `listening_reviews (9).csv`
- [Initial-testing protocol](datasets/patch_pilot_v1/review_updates/2026-11-30_csv9/quality_protocol.initial_testing.json)
- [Source/evidence hashes](datasets/patch_pilot_v1/review_updates/2026-11-30_csv9/manifest.json)

This snapshot corrects six CSV-7 decisions and adds one Pass review. Earlier
CSV-5/CSV-7 snapshots remain unchanged. There are now three NFE-4 failures, and
40 known labels in total. The v1.1 weights use superseded decisions and select
three reviewed failures against CSV 9; a newer research candidate is separate.

Exact protocol name: **`rababb-human-listening-initial-test-v1`**.
Its scope is user-authorized initial testing, not recorded final quality-team approval.

Collection is complete: 12 prompts, two seeds, three target positions and NFE
4/8/16/32 produced 288 measured observations. The GPU smoke and canonical
reference equivalence passed, with matching state/noise checks. All 240 unique
WAVs and all 288 comparisons were audited.

Listening review remains partial: **33 Pass, 7 Fail, 248 unknown** outcomes.
Forty-two rows have human reviews, including two explicit Unknowns; 246 rows are
unreviewed. Eleven patch comparisons in two prompt families have known labels.
Unknowns remain masked. Automatic scores did not manufacture additional labels.

Dataset SHA-256:
`05930bcd64e631546c81494c793026f61776f82e5649152f769a9c47a18b6bd7`.
Review CSV SHA-256:
`e4a6a34a10842d497e7e871729b873ca0834f0c2bcd0050d7d427a1b58f54ed0`.

## Train on CPU without CUDA or Modal

Follow [CPU_SETUP.md](CPU_SETUP.md). Use Python 3.11 and the pinned CPU requirements.
Training does not require audio files, dots.tts, GPU inference or a payment method.
From `nfe-predictor-training/`, after creating the environment:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe scripts/train_partial_review_smoke.py --observations datasets/patch_pilot_v1/review_updates/2026-11-30_csv9/observations.training_v2.jsonl --output artifacts/shivani-csv9-smoke-new
```

On Apple Silicon macOS:

```bash
./.venv/bin/python -m pytest tests -q
./.venv/bin/python scripts/train_partial_review_smoke.py --observations datasets/patch_pilot_v1/review_updates/2026-11-30_csv9/observations.training_v2.jsonl --output artifacts/shivani-csv9-smoke-new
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

The original frozen candidate uses 100 epochs and seed 42 on CSV-5 labels. It passed numerical export and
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

The intonation criterion is now explicit: unnatural or meaning-changing
intonation fails; natural variation is acceptable. This clarification is user
confirmed for initial testing, not final team approval.
