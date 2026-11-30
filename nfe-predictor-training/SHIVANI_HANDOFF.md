# Shivani: shared CPU data and training handoff

Use **feature/nfe-predictor-training** for shared data/setup and your own model.
Rababb's model and research remain on **rababb/feature/nfe-predictor-training**.
No merge into main or overwrite of teammate models is part of this handoff.

## Audio folder and proposed common protocol

The [audio-review handoff](docs/listening_review_handoff.md) describes the portable
ZIP containing all 270 original WAVs, the current reviews and an offline listening
page. The archive is prepared locally outside Git; Rababb can upload/share it.
The [protocol proposal](docs/protocol_unification_proposal.md) explains the eight
ASR/reference conflicts and the agreement needed before a unified final export.
The proposal is a draft. Neither source dataset has been relabeled or approved
by adding these documents.

Shivani reported that all 194 shared-branch tests passed on her Mac, both
separate baselines exported checkpoints and three-seed family holdouts ran.
The expanded research/state suite remains Windows-tested by this agent.

## Latest addition: focused CSV 2 and combined initial data

Rababb supplied 24 additional attested reviews: **15 Pass and 9 Fail** from
seed-44 audio in p010/p037/p047. The [focused snapshot](datasets/patch_pilot_v1/review_updates/2026-11-30_focused2/README.md)
retains these exact decisions and their evidence. Twelve new measurements remain
unknown. Its initial-testing protocol is `rababb-human-listening-focused-initial-v1`.
Human verdicts are retained separately from conflicting ASR screens; eight
reviewed tongue-twister rows would be blocked by the old automatic gate.

The [combined snapshot](datasets/patch_pilot_v1/review_updates/2026-11-30_state_v1/README.md)
has **324 observations: 52 Pass, 18 Fail and 254 unknown**, with 70 known
outcomes in 19 contexts across five families. It preserves both source
protocols. This is partial initial data; no final approval or independent final
quality test is claimed. Do not rename protocols to bypass final-training checks.

The existing CPU smoke command can run the focused snapshot separately:

```powershell
.\.venv\Scripts\python.exe scripts/train_partial_review_smoke.py --observations datasets/patch_pilot_v1/review_updates/2026-11-30_focused2/observations.training_v2.jsonl --output artifacts/shivani-focused2-smoke-new
```

The focused CPU smoke passed 20 epochs: loss 0.71447 to 0.60635, zero gradient from unknown labels, exact checkpoint reload. The shared suite passed 194 tests with three optional skips. The shared branch retains your model code. Rababb's causal state capture and
model comparisons are on the separate research branch. Their labels join only
after exact state/noise/hidden/reference replay; old labels never apply to new
adaptive trajectories. The older CSV-10 handoff below remains available.

## Earlier nightly dataset: CSV 10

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
Original agent validation reviewed Mac wheels without Mac execution. Shivani has since reported 194 shared-branch tests passed on her Mac. Cross-platform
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
