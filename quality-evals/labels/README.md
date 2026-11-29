# labels

Intelligibility labels and training targets for the adaptive-NFE predictor: for each request (prompt, seed,
speaker) and each candidate NFE budget, did the clip meet the quality bar? Built on `../wer_cer` (Whisper + WER/CER)
and `../../wav-validation` (the generation-cap rule).

**Status: provisional.** The thresholds are the predictor team's proposal
(`nfe-predictor-training/datasets/patch_pilot_v1/quality_protocol.proposed.json`, `team_approved: false`), and the
labels are request-level (one NFE per whole clip). Patch-level labels (one NFE per 160 ms patch) need
counterfactual patch audio that has not been collected yet; the fields below are named so they can be mapped onto
the `patch-nfe-v2` schema later.

## Files

| File | What it does |
|---|---|
| `attribution.py` | Why a clip's transcript differs from its text: `invalid` / `unintelligible` / `truncation` / `repetition` / `extra_speech` / `pronunciation` (all flags kept, one `primary` for display) |
| `labels.py` | Per-clip pass/fail, per-request targets (per-budget vector + mask), report, listening sheet. CLI |
| `tests/` | 34 tests; no audio or Whisper needed |
| `results/nfe_benchmark_xvector/` | Labels for the 486 xvector_4090 benchmark clips (54 prompts x 9 NFE, one voice, seed 42) |

## Run

```bash
cd quality-evals/labels            # same Python environment as ../wer_cer (requirements.txt there)
python -m pytest -q tests

# 1. Score the clips (one JSON per Whisper model; add seed / speaker_id columns for multi-seed datasets)
python ../wer_cer/score_demo.py --manifest manifest.csv --run-id my_run --out scores/wer_cer_small.json
# 2. Label them. max-generate-length is required per run: without it a clip cut by the cap looks like an early stop
python labels.py --scores small=scores/wer_cer_small.json --max-generate-length my_run=80 \
    --speaker-sim ../speaker_sim/results/watai_exp/clips.csv --out-dir labels_out
```

`--scores` can be repeated with another Whisper model; a label is then kept only when every model agrees, otherwise
it is unknown (`asr_disagreement`). The published results use Whisper `small` only.

## How a clip is labelled

Rules apply in this order, per ASR model (`labels.judge`):

| # | Rule | Label | Reason |
|---|---|---|---|
| 1 | Clip invalid: ASR rejected it (silent / under 0.5 s), leaked voice-prompt intro, or cut off by the generation cap | unknown | `candidate_<flag>` |
| 2 | No reference word recognised, early stop (`truncation`), or a repetition loop | **fail** (needs no reference) | `fails_<flag>` |
| 3 | WER > 0.10 or CER > 0.10 | **fail** | `fails_absolute` |
| 4 | NFE-32 clip of the same request missing or invalid | unknown | `reference_missing` / `reference_invalid` |
| 5 | WER more than 0.05, or CER more than 0.03, worse than the NFE-32 clip | **fail** | `fails_delta_only` |
| 6 | Otherwise | **pass** | `pass` (`pass_reference` for NFE 32 itself) |

Attribution details (`attribution.py`):

- **truncation**: reference words are missing after the last correctly heard word *and nothing was said after it*,
  and the clip is below the cap. A garbled ending ("by q 4" -> "by like you for") is pronunciation, not truncation.
- **cap**: `wav_validation.checks.cap_check` (0.16 s per patch, 0.01 s tolerance). Reaching the cap is invalid only
  when it may have cut the sentence; if the whole sentence was heard it is judged normally (`reached_cap`), and if a
  repetition loop ran the clip into the cap, the loop is the failure.
- **repetition**: an n-gram (n <= 4) repeated back to back where one copy is an inserted word; repeats that are in
  the text ("that that") do not count.
- **extra_speech**: inserted words before the first or after the last reference word, only when that word was heard
  correctly. "gnocchi" -> "new cave" is one mispronounced word, not extra speech.
- Word error counts equal `wer_scoring.py`'s `no_intro` counts on all 972 published clips (tested).

## Request targets (`request_targets.jsonl`)

- `budgets`, `targets`, `mask`, `all_tested_failed`: the predictor's training format (`training.targets.PatchTarget`):
  `targets[i]` is 1.0 for a pass, `mask[i]` is 1 only for a known label. Unknown is never a failure.
- `status`: `target` (a pass, and every lower budget is a known fail), `target_upper_bound` (a pass, but a lower
  budget is unknown), `no_acceptable_candidate` (all nine budgets known and failed), `unknown`.
- `min_pass_nfe`: the smallest passing budget. A summary for reports, Tony's policy and Eric's calibration; train on
  the vector + mask. Pass/fail is not forced to be monotonic in NFE; `non_monotone` marks a fail above a pass.
- `no_acceptable_reason`: `nfe_invariant_errors` when the same reference word is wrong at every budget (listed in
  `nfe_invariant_errors`, with every spelling Whisper produced), otherwise `budget_failures`.

## Results: `results/nfe_benchmark_xvector/` (Whisper small, 486 clips)

| Clip labels | Count |
|---|---|
| pass | 272 (240 + 32 NFE-32 references) |
| fail: absolute bar | 47 |
| fail: worse than NFE 32 only | 4 (each one wrong word against a perfect NFE-32 clip) |
| fail: early truncation | 3 (p015 NFE 12, 16, 32 end without "in total") |
| fail: repetition | 1 (p043 NFE 20 loops "no no no ..." into the cap) |
| unknown: cut by the 12.8 s cap | 157 (long prompts) |
| unknown: NFE-32 clip cut by the cap | 2 |

| Requests (54) | Count |
|---|---|
| target | 33: min_pass_nfe 4 for 31, 10 for p022, 32 for p023 |
| target_upper_bound | 1: p043 (passes at 10; 4-8 cut by the cap) |
| no_acceptable_candidate | 3, all `nfe_invariant_errors`: p019 "siobhan", p020 "pass" -> "past", p050 "grazed", "gnawed" |
| unknown | 17 (long prompts: every budget cut by the cap) |

What this means for the predictor:

- **The pass rate barely depends on NFE** (0.78-0.86 of known labels at every budget), and NFE 4 already passes for
  31 of 34 requests with a pass (91%). On this data the label mostly says "is this prompt hard", not "how many
  steps". A useful predictor has to beat "always pick the lowest budget".
- 9 of 34 requests with a pass (26%) are non-monotone (a fail above a pass): with one seed, single draws are noisy.
- Every no-acceptable-candidate request has the same wrong word at every NFE, including 32: rare names or words the
  voice (or Whisper) always gets wrong, not budget failures.
- Long prompts are almost all unknown (censored by the 12.8 s cap), so the labels cover short and medium prompts.

## Manual check

`results/nfe_benchmark_xvector/listening_sheet.csv` has three clips, each paired with its NFE-32 clip (audio paths
are relative to `tts_eval/runs/nfe_benchmark/`). It shows only the sentence and what to listen for;
`listening_key.csv` has what Whisper heard and the automatic label, to open after listening. Each clip checks one
rule that other labels depend on:

| Clip | Checks | Labels it covers |
|---|---|---|
| p015 NFE 12 | Early stop vs Whisper dropping quiet final words | all 3 truncation labels |
| p020 NFE 4 | Whether an error at every NFE is the voice or Whisper ("pass" -> "past") | the 3 no-acceptable-candidate requests (27 clip labels) |
| p033 NFE 10 | Whether an NFE-specific failure is real ("January to March" -> "Jandimar", only at NFE 10) | NFE-specific pronunciation fails |

Three verdicts are examples, not an accuracy estimate. Pending: the listening verdicts, and Atharv's speaker-quality
acceptance (`sim_ref` is carried in `clip_labels.csv`, with no threshold yet).
