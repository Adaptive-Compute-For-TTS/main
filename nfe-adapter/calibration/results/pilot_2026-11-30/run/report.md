# NFE predictor calibration: calib-pilot-2026-11-30

> **PILOT: 16 reviewed patch contexts in 5 prompt families. Development family holdouts that were inspected repeatedly. Not a final validation; do not ship these thresholds.**

|  |  |
|---|---|
| Created | 2026-12-01 |
| Unit | audio_patch |
| Predictions | runs/pilot/predictions.csv |
| Model | v3 patch-state ensemble (text + PCA4 hidden state, mean of three MLPs, seeds 42/43/44), held-family predictions from Rababb's development folds |
| Labels | rababb-human-listening-initial-test-v1 and rababb-human-listening-focused-initial-v1 (human listening, initial; not team-approved) |
| Code | f92fe4c |

## Data

16 patches in 16 utterances (1.0 patches each on average), 5 prompts in 5 families, seeds [42, 43, 44]. Fallback NFE 32. Savings and new failures are measured against fixed NFE 32.

| NFE | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| labeled | 100.0% | 100.0% | 100.0% | 100.0% |
| pass rate | 62.5% | 62.5% | 81.2% | 100.0% |
| failures | 6 | 6 | 3 | 0 |

- Fully labeled patches: 16 of 16. Among them, 0 pass at no budget, and 2 pass at some NFE and fail at a larger one (a sign of label noise).
- Quality bar: new failures as a share of **patches**. With 5 families, the best possible 95% bound is 45.1%; a target of 2.0% needs at least 149 families with zero new failures.

## Fixed budgets, oracle and reference

The oracle picks the smallest budget with a known pass for each patch. No predictor beats it. `dp_reference` is the cheapest schedule for the chosen tau if the patch count were known in advance; the online rule cannot beat it.

| policy | failure | coverage | mean NFE | saved (eager) | saved (switch x0) | switches/utt |
|---|---|---|---|---|---|---|
| fixed_nfe_4 | 37.5% | 100.0% | 4.0 | 87.5% | 87.5% | 0.0 |
| fixed_nfe_8 | 37.5% | 100.0% | 8.0 | 75.0% | 75.0% | 0.0 |
| fixed_nfe_16 | 18.8% | 100.0% | 16.0 | 50.0% | 50.0% | 0.0 |
| fixed_nfe_32 | 0.0% | 100.0% | 32.0 | 0.0% | 0.0% | 0.0 |
| oracle | 0.0% | 100.0% | 9.5 | 70.3% | 70.3% | 0.0 |

## Calibrators (cross-fitted by family)

Raw model output on known labels: Brier 0.185, ECE 0.212. Lower is better. The table scores each calibrator on families it did not see, with its recommended schedule.

| method | scope | Brier | ECE | schedule | tau | failure | new (95% UB) | saved | switches/utt | fallback |
|---|---|---|---|---|---|---|---|---|---|---|
| identity | shared | 0.185 | 0.212 | – | – | – | – | – | – | – |
| temperature | per_budget | 0.207 | 0.209 | – | – | – | – | – | – | – |
| temperature | shared | 0.198 | 0.213 | – | – | – | – | – | – | – |
| platt | per_budget | 0.224 | 0.192 | – | – | – | – | – | – | – |
| platt | shared | 0.213 | 0.149 | – | – | – | – | – | – | – |
| isotonic | per_budget | 0.206 | 0.146 | – | – | – | – | – | – | – |
| isotonic | shared | 0.202 | 0.241 | – | – | – | – | – | – | – |

## Selected policy

Nothing saves compute while keeping the 95% bound on new failures (patches) at or below 2.0%. `policy.json` sends every request to the baseline NFE 32 (requested fallback: 32); every raw threshold is 1.0.


`policy.json` thresholds are in the model's raw output space (the calibrated tau mapped back through the calibrator), so the predictor applies them to its raw sigmoid outputs:

| NFE | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| raw threshold | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

A raw threshold of 1.0 turns that budget off in practice.

`selection` in `policy.json`: rule `independent`, `lookahead_patches` 1. The predictor ignores this block until it implements the schedule.

## Tradeoff for `identity__shared`

Pareto front over every schedule and tau (lower failure, more `saved_eager`). Full sweep: `<method>__<scope>/sweep.csv`.

| schedule | tau | failure | new | new (95% UB) | saved | switches/utt | fallback |
|---|---|---|---|---|---|---|---|
| independent | 0.890 | 0.0% | 0 | 45.1% | 25.0% | 0.0 | 0.0% |
| independent | 0.580 | 12.5% | 2 | 46.2% | 52.3% | 0.0 | 0.0% |
| independent | 0.530 | 18.8% | 3 | 46.2% | 61.7% | 0.0 | 0.0% |
| independent | 0.500 | 25.0% | 4 | 50.0% | 65.6% | 0.0 | 0.0% |

## How to read this

- Every number comes from cross-fitted (out-of-fold) probabilities, split by prompt family. The threshold and schedule are still tuned on the same families, so expect held-out results to be a little worse. Nishant's held-out comparison is the final check.
- Intervals resample families, not patches, because patches of one family are not independent. A bootstrap bound is 0 when no failure is seen, so the family bound is exact (Clopper-Pearson) and the patch bound is floored at the exact zero-failure bound for the family count.
- Patch labels are counterfactual: each was measured from a fixed preceding state, changing only that patch's NFE. The evaluation scores each patch's choice alone and cannot see how earlier choices change later audio.
- Switch cost: 0.0 x one patch at the new NFE (optimized path, gpu-executor/docs/design/mixed-nfe-kv-cache.md). The eager column has no switch cost.
- Unknown labels never count as a pass or a fail; `coverage` is the share of patches scored.
- Each context is an isolated intervention: one patch at the candidate NFE, all other patches at NFE 32. Savings are for the target patch only, not for whole utterances; no NFE switches are counted.
- With 5 families, the smallest possible 95% bound on new failures is 45%, so no quality target below that can be shown.
- The family holdouts were already used to choose the model, so these numbers are optimistic.
