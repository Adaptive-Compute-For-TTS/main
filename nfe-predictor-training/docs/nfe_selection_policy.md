# Turning pass estimates into an NFE choice

The predictor's job is ultimately to recommend an NFE budget. The original v1
package supplied probabilities only. [v1.1](../model_artifacts/v1_1_candidate/README.md)
adds the actual decision function without changing trained weights or labels.

## Decision rule

`recommend(prompt, patch_index)` returns an integer `nfe`, `recommended_nfe`,
the selection reason and the underlying estimates.

The default returns **reference NFE 32**, because adaptive quality is not yet
validated. With `experimental=True` / `--experimental`, it:

1. Checks the inputs against the recorded training feature ranges.
2. Considers only heads with training observations: currently 4/8/16/32.
3. Chooses the smallest budget with pass estimate at least the preset threshold.
4. Falls back to reference NFE 32 for extrapolation or no qualifying budget.

The default experimental cutoff is **0.95**, configurable through `threshold`
or `--threshold`. This is a preset numerical cutoff, not a validation-fitted
threshold, calibrated confidence or quality guarantee. The range check is only
a simple extrapolation guard. No production deployment or final quality approval
is inferred from implementing the rule.

`score()` / `--scores-only` retain the legacy probability-only behavior.

## Actual test

```bash
python predict.py --prompt "The kettle is already on the stove." --patch-index 0 --experimental
```

The saved model estimates Pass at about 0.9698 for NFE 4. The new selector
therefore returns **NFE 4**, the cheapest supported qualifying budget. In the
reviewed seed-43 context, that choice passed, while NFE 8 and 16 failed.

Incorrect pass estimates for some budgets do not automatically mean the
selector chose those budgets. We must evaluate the selected budget's outcome.
It still requires independent validation; this example is from training data
and the probabilities remain uncalibrated.

## Current pilot decisions and coverage

The evaluation uses the 72 exact counterfactual contexts in the frozen pilot.
Only the actually selected budget's human label is counted; unknowns stay
unknown. Cost is summed emitted NFE across each selected isolated intervention
and its paired fixed-32 reference, including downstream length changes.

| Rule | NFE 4 / NFE 32 choices | Known Pass / Fail / Unknown selected outcomes | Emitted-NFE saving |
| --- | --- | --- | --- |
| Reference default | 0 / 72 | 7 / 0 / 65 | 0.000% |
| Experimental 0.95 + range guard | 12 / 60 | 9 / 0 / 63 | 0.709% |
| Fixed-4 baseline | 72 / 0 | 9 / 0 / 63 | 3.421% |

All nine known experimental outcomes are from comparisons used in training.
There are **zero quality-labeled outcomes from held-out families** in this
report. The fixed-4 baseline matches the reviewed outcomes, so these data do
not demonstrate a learned policy advantage. The remaining 63 outcomes cannot
be counted as successes. These costs are not measured full adaptive-trajectory
speedups; changing successive patch budgets changes later generation states.

The conservative reference default also has limited reviewed coverage; NFE 32
is the existing experimental reference, not a promise that speech will pass.

## Reproduce the evaluation

From `nfe-predictor-training/`, after extracting the v1.1 package:

```powershell
.\.venv\Scripts\python.exe -m experiments.evaluate_selection_policy --bundle PATH_TO_EXTRACTED_NFE_Predictor_v1_1_Candidate --observations datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl --cost-records docs/results/partial_review_csv5_automatic_audit.jsonl --output artifacts/policy-evaluation-new.json
```

Both model and evaluation run on CPU. Inference itself needs NumPy only.
The output includes the selected NFE/reason for every context, unknown coverage,
training/family overlap, fixed-budget baselines and actual source/cost hashes.
Machine-readable findings: [policy evaluation](../model_artifacts/v1_1_candidate/policy_evaluation.json).

Final selection still requires a calibrated rule, independent reviewed data and
live patch-worker integration. Adding the decision layer completes the software
path; it does not by itself establish reliable speech quality.
