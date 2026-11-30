# CSV-10 research candidate: corrected quality labels

This is the updated **canonical six-input/nine-output MLP**, trained on
Rababb's final-for-tonight CSV-10 reviews. It is a research candidate and
numerical integration artifact, **not a validated quality-safe final policy**.

The [versioned dataset](../../datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/README.md)
contains 37 Pass, 9 Fail and 242 unknown outcomes. Forty-six labels in 13
contexts cover three prompt families. Five failures occur at NFE 4. Earlier
Pass decisions for some recordings were corrected; this is why the old v1.1
experimental selector now selects four reviewed failures on the corrected data.

## Files and inference

- `WATai_NFE_Predictor_v2-csv10-research_Candidate.zip`: weights, CPU checkpoint,
  shared extractor, preprocessing, data/review evidence, model card, integrity
  manifest and standalone inference.
- `release_report.json`: actual development comparisons and export verification.
- [Numerical parity and overhead](../../docs/results/failure_search_csv10_2026_11_30/tony_parity.json):
  all 72 checked cases exactly match Tony's pinned NumPy adapter.
- [Policy evaluation](../../docs/results/failure_search_csv10_2026_11_30/updated_model_policy.json):
  known outcomes, unknown coverage, fixed controls and cutoff sensitivity.

Unzip and install `requirements-inference.txt` (Python 3.11 / NumPy 2.2.6 only):

```bash
python predict.py --prompt "The kettle is already on the stove." --patch-index 0
```

Default output recommends NFE 32. `--experimental` enables the uncalibrated
cutoff/range policy; at the preset 0.95 this version also returns 32 throughout
the existing 72-context pilot. It therefore saves no NFE on that audit. It has
12 reviewed selected Pass outcomes, zero reviewed selected Fail outcomes and
60 unknown selected outcomes. This is not proof of preserved quality.

Inputs remain prompt text statistics plus zero-based patch index, without
hidden TTS states or generated audio. Supported budgets are 4/8/16/32; untrained
6/10/12/20/24 heads remain null in public scores and cannot be selected.

## Training and limits

Same existing MLP/trainer: 6 → 64 → 32 → 9, ReLU, dropout 0.1 in training,
masked BCE, Adam 0.001, fixed seed 42. Development comparison of 20/100/300
epochs over seeds 42/43/44 selected **20 epochs**. Mean family-development Brier
scores were 0.185978 / 0.308182 / 0.323416. Always-Pass Brier is 0.195652.
Seed-42 family holdouts still predict all nine failures as Pass at cutoff 0.5.
The folds were used for selection and are not untouched final tests.

Six feature recipes were rerun in 72 fits. PCA1 of basic-plus-rich counts has
the lowest observed mean development Brier, 0.176298, but misses 4/7/8 of nine
failures across seeds. No feature configuration establishes final quality-safe
compute savings. The canonical baseline is retained for its existing inference
contract; it is not declared the best quality model.

Final quality-team approval, broader independent reviewed coverage, calibration,
an untouched final evaluation and live worker rollout validation are outstanding.
The exact initial-testing protocol is `rababb-human-listening-initial-test-v1`.
Natural intonation variation is acceptable; unnatural or meaning-changing
intonation fails. No approval or listening verdict was invented.

See [the complete research/failure report](../../docs/failure_search.md) for
paired audio diagnostics, actual failures, feature/cost comparisons and commands.
Microbenchmarks were collected while GPU discovery was active; they are
informative local overhead measurements, not isolated final latency claims.
Mac wheels were reviewed; no Mac execution is claimed.
