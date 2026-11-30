# Shivani: shared CPU data and training handoff

Use **feature/nfe-predictor-training** for shared data/setup and your own model.
Rababb's model and research remain on **rababb/feature/nfe-predictor-training**.
No merge into main or overwrite of teammate models is part of this handoff.

## Latest dataset: final-for-tonight CSV 10

- [observations.training_v2.jsonl](datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/observations.training_v2.jsonl)
- [Exact source reviews](datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/human_review_evidence.csv)
- [Protocol and user clarification](datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/quality_protocol.initial_testing.json)
- [Hash manifest](datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/manifest.json)
- [Coverage, revisions and CPU smoke evidence](datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/README.md)

Rababb designated CSV 10 as tonight's final review file. There are **37 Pass,
9 Fail and 242 unknown outcomes** across 288 measured observations. Forty-nine
rows have explicit reviews (including three Unknowns); 239 are unreviewed.
Known labels cover 13 comparison contexts and three families, p001/p004/p010.
There are five NFE-4 failures, three NFE-8 failures, one NFE-16 failure and no
reviewed NFE-32 failure. Do not invent one to balance the data.

The exact protocol is **rababb-human-listening-initial-test-v1**. It is
user-authorized initial testing; final quality-team approval is not recorded.
Unnatural or meaning-changing intonation fails; natural variation is acceptable.
Voice changes also appear in the actual Fail notes. Earlier CSV-5/7/9 versions
remain intact, but corrected decisions supersede old decisions for the same audio.

The original GPU smoke, canonical executor equivalence and state/noise checks
passed. All 240 original WAVs and matched prefixes were revalidated for this
snapshot. No automatic score filled a human label. Dataset SHA-256:
`1d492c25fc01d8fa32016026b1909571bcde57cd5d887fa8adcc38d6ba351517`.
Source CSV SHA-256:
`8774c510d6c15cd536aa19b2d592fccae0be9e686ea25a392c80861b0843df31`.

## CPU training without CUDA or Modal

Follow [CPU_SETUP.md](CPU_SETUP.md): Python 3.11, pinned CPU requirements.
No GPU, dots.tts, audio download, payment method or second framework is needed.
From nfe-predictor-training/ on Windows:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe scripts/train_partial_review_smoke.py --observations datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/observations.training_v2.jsonl --output artifacts/shivani-csv10-smoke-new
```

On macOS replace the interpreter with `./.venv/bin/python`. Use a new output
directory. This reuses the six-input/nine-output MLP, shared features,
normalization, masked BCE, Adam and seeded loaders. Checkpoints, NPZ weights,
preprocessing and a report are saved locally. Unknown logits have zero loss
gradient. This command is train-only engineering verification, not final quality
validation. The shared branch suite passed 194 tests / three optional skips.
Mac wheel compatibility was reviewed; no Mac tests were executed. Cross-platform
results need not be bit-for-bit identical.

## Model and research status

The original v1.1 model used superseded CSV-5 decisions. Its experimental policy
selects four reviewed failures against CSV 10. Old zero-failure audit tables
describe their older label snapshot; they are not current quality evidence.

Rababb reran the existing CPU candidate grid and six feature recipes using CSV
10. The separate research branch contains the updated weights, frozen extractor,
preprocessing, numerical parity, feature-ablation and quality/compute reports:

- [Rababb handoff](https://github.com/Adaptive-Compute-For-TTS/main/blob/rababb/feature/nfe-predictor-training/nfe-predictor-training/RABABB_HANDOFF.md)
- [Updated research model](https://github.com/Adaptive-Compute-For-TTS/main/tree/rababb/feature/nfe-predictor-training/nfe-predictor-training/model_artifacts/v2_csv10_research)
- [Why archived team data cannot be copied into patch labels](https://github.com/Adaptive-Compute-For-TTS/main/blob/rababb/feature/nfe-predictor-training/nfe-predictor-training/docs/team_dataset_reuse.md)

These are research artifacts, not a validated final policy or completed live
worker rollout. More independent reviewed families, quality-protocol approval,
separate calibration and an untouched final test remain necessary. Additional
failure-search audio is separate and unreviewed until a person evaluates it.

Original audio stays in WATai_Patch_Pilot_Review_2026-11-29, outside Git. It is
needed for independent listening but not CPU training on the exported JSONL.
