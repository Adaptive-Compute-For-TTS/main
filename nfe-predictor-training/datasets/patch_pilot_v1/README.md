# Real patch pilot: collection and label review

This directory contains the original collection plan, the proposed protocol,
and a [partial human-reviewed initial handoff](initial_handoff/README.md).
The handoff contains 27 reviewed passes, two failures and 259 unknown outcomes;
it is authorized for initial testing, not a final team-approved quality dataset.

The original planning files contain zero measured training labels. Every outcome in
`collection_plan.jsonl` is null. These rows are collection instructions, not
`patch-nfe-v2` observations, and cannot be passed to the training loader.

The existing pilot supplies 12 prompts, two seeds, early/middle/late target
positions and budgets 4/8/16/32: up to 288 observation rows. Actual indices and
row counts depend on the generated patch count. Prompt text is reused from the
existing manifest; legacy full-utterance benchmark outcomes are not reused.
`dataset.json` records the source hashes and planned coverage.

## Label protocol

`quality_protocol.proposed.json` makes the proposed screening thresholds and
listening requirements explicit. The numerical thresholds come from the
existing pilot examples. They require quality-team review; creating this file
does not establish that they are scientifically valid or team-approved.
Numeric speaker-similarity thresholds remain unset; paired listening must still
check speaker preservation.

Missing, unreliable and unreviewed evidence stays unknown. Both audio files,
their hashes, matched starting state/noise, checkpoint, conditioning and executor
equivalence must be verified before a label can be accepted. Review the target
patch with surrounding context and the full utterance; do not infer local patch
quality from WER alone. Prompt-family IDs are also pending review.

## Collect real observations

Use the separate CUDA/dots.tts environment described in
[the pilot guide](../../PATCH_PILOT_README.md#install-and-run), the
[Windows AMD ROCm setup](../../ROCM_COLLECTION.md), or the
[explicit float32 CPU collection environment](../../CPU_COLLECTION.md).
The small CPU training environment does not include dots.tts. Before collection,
pin and confirm the model revision, speaker/conditioning, runtime and solver.

The existing `scripts/generate_patch_pilot.py` performs a real-model smoke run,
checks executor equivalence and records incoming-state/noise hashes before
scaling to the full pilot. Its CPU dry run only describes planned work:

```powershell
# From the monorepo root: no model, audio, or labels are generated.
python nfe-predictor-training/scripts/generate_patch_pilot.py --dry-run
```

The existing `scripts/modal_patch_pilot.py` can run collection in an already
configured Modal workspace. Its automatic provisional scoring is exploratory;
those outputs still require the paired review and approval steps below.

## Review and export real labels

1. Generate actual candidate/reference audio and verify the recorded equivalence,
   incoming state/noise, audio hashes and truncation checks.
2. Run `scripts/score_patch_pilot.py` without `--auto-provisional`, using the
   explicit, reviewed thresholds. Its first run writes the audio-bound
   `listening_review_template.csv` beside the collected observations.
3. Have the designated reviewers fill that generated queue after listening.
   Preserve its candidate/reference identity hashes. There is deliberately no
   prefilled listening-pass file here.
4. Review the acceptance protocol with the quality team and record the actual
   approval and version. Re-run the existing scorer with `--reviews` and
   `--approved-protocol-version` only after that review. It produces
   `observations.training_v2.jsonl` with verified provenance and missing-label masks.
5. Validate prompt families and label support. The initial pilot is a feasibility
   dataset, not sufficient evidence of final held-out reliability.

Real training then uses the existing
[experiment command](../../docs/training_experiments.md#run-with-reviewed-data)
with that exported JSONL and the exact approved protocol. Large raw runs and
audio remain local. Rababb's frozen model package, feature experiments and
audio-quality reports are published separately on
[`rababb/feature/nfe-predictor-training`](https://github.com/Adaptive-Compute-For-TTS/main/tree/rababb/feature/nfe-predictor-training/nfe-predictor-training).
The shared partial dataset handoff includes review evidence and collection
identity; the separate model branch preserves Shivani's own model workflow.
