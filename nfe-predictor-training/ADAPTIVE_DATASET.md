# Adaptive NFE collection

The [smoke plan](configs/adaptive_dataset_smoke_v1.json) uses one short prompt
and one long prompt, two reference speakers, two seeds, and the first and last
patches. It compares 4, 8, 16 and 32 NFE at each target patch. All other patches
run at 32. The plan contains up to 64 candidates and uses development prompts
only.

The [quick plan](configs/adaptive_dataset_quick_v1.json) keeps one training
prompt and seed and collects its first patch for both voices and all four
budgets. See the [pilot results](datasets/adaptive_dataset_quick_v1/README.md).
The [reserved prompt manifest](configs/adaptive_dataset_heldout_prompts_v1.json)
fixes four validation and four test families for a separate collection. They
have no generated audio or scores in this pilot. The older sweeps are
development evidence.

## Plan and collect

From the team repository root, use the pinned runtime and scheduler patch
described in [PATCH_PILOT_README.md](PATCH_PILOT_README.md). Pass the paths to
the two existing reference WAVs. Their hashes are pinned in the plan. Run
collection once per speaker/seed shard, or omit `--shard` to collect all four.

```sh
dataset=nfe-predictor-training/runs/adaptive-dataset-smoke-v1
driver=nfe-predictor-training/scripts/adaptive_dataset.py

python "$driver" plan --out-dir "$dataset"

python "$driver" collect --out-dir "$dataset" --shard speaker-a:42 \
  --speaker "speaker-a=$SPEAKER_A_WAV"
python "$driver" collect --out-dir "$dataset" --shard speaker-b:42 \
  --speaker "speaker-b=$SPEAKER_B_WAV"
```

Rerun the same command to resume. Each completed WAV, trace, and optional
reference state is saved together. The collector checks previously saved
WAVs and state hashes before reusing them. Use one collection process per
shard. The default backend is CUDA with bfloat16. Use `--device cpu
--cpu-threads 6` with a separate output directory for a local float32 run.
Run the `report` command to refresh coverage after collection or scoring.

The captured state is indexed by patch number in `hidden_last.npz` and
`captured_features.json`. The reference trace records the hidden, state, and
noise hashes used to verify every matched candidate. These files are raw
collection evidence for the model team’s state loader.

## Score and report

Use the shared scoring environment and run the existing patch scorer once per
shard, with the same speaker reference used to generate it. The numeric
cutoffs here come from the pilot's provisional protocol. A listening verdict
and team approval remain separate evidence.

```sh
shard="$dataset/shards/speaker-a-seed-42"
python nfe-predictor-training/scripts/score_patch_pilot.py \
  --input "$shard/observations.unscored.jsonl" --speaker-ref "$SPEAKER_A_WAV" \
  --max-wer 0.10 --max-cer 0.10 --max-wer-delta 0.05 --max-cer-delta 0.03

python "$driver" report --out-dir "$dataset"
```

`candidate_manifest.jsonl` lists planned and collected candidates, the frozen
prompt-family splits, relative paths to the audio and captured state, and
linked evaluation results when available. `coverage.json` counts outcomes
for each speaker and seed. The whole-utterance archives remain separate
baseline evidence. Generated artifacts and reference recordings stay in
local or team-approved storage.

## Consolidate the archive and pilot

`scripts/build_dataset_inventory.py` joins the original archive's sweep rows
and WAV flags with the published utterance labels and speaker scores. It
indexes the two November 30 patch snapshots and joins new candidate evidence
by comparison ID, NFE, and audio hash. Whole-utterance scores stay attached to
whole utterances. The original patch snapshots retain their initial review
protocols and unknown outcomes.

The source revisions and paths are recorded in the script. Pass the old
`watai_exp` checkout, the two published score CSVs, and the new run manifest:

```sh
python nfe-predictor-training/scripts/build_dataset_inventory.py \
  --archive-root "$WATAI_EXP" --request-labels "$UTTERANCE_LABELS_CSV" \
  --speaker-scores "$UTTERANCE_SIM_CSV" \
  --new-patch-manifest "$quick_run/candidate_manifest.jsonl" \
  --wav-checks "$quick_run/wav_checks.jsonl" \
  --asr-screening "$quick_run/asr_screening.jsonl" \
  --speaker-screening "$quick_run/speaker_screening.jsonl" \
  --out-dir nfe-predictor-training/runs/dataset-inventory-v1
```

The screening inputs are optional. `validate_dataset_audio.py` writes
`wav_checks.jsonl` from a downloaded run. The two other screening files link
existing ASR or speaker-similarity results by comparison ID, NFE, and candidate
audio hash. Screening measurements stay separate from listening verdicts and
approved training labels.
