# NFE predictor calibration: calib-v0-interim

> **INTERIM: provisional labels and a stand-in model. Do not use these thresholds in production.**

|  |  |
|---|---|
| Created | 2026-11-21 |
| Predictions | runs/interim/predictions.csv |
| Model | STAND-IN: per-budget L2 logistic regression on text-only features, out of fold over 6 prompt folds (scripts/interim_standin.py). Not the team's MLP. |
| Labels | provisional-v0: pass if WER <= WER(NFE 32) + 0.05 and SIM >= SIM(NFE 32) - 0.02, same prompt (nfe_calibration.labels). Not the team's quality definition. |
| Code | fa1cb2f |

## Data

36 utterances from 36 prompts, seeds [42]. Budgets: [4, 8, 16, 32]. Fallback NFE 32; savings are against running every utterance at NFE 32, which is also the quality reference for excess failure.

| NFE | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| pass rate | 72.2% | 66.7% | 77.8% | 100.0% |
| failures | 10 | 12 | 8 | 0 |

- Utterances with no passing budget: 0.
- Utterances that pass at some NFE and then fail at a larger one: 13 of 36. Many of these mean the labels are noisy (one generation per cell), and a text-only model cannot predict noise.
- With 36 prompts, the best possible 95% upper bound on new failures (zero seen) is 8.0%. To show <= 2.0% needs at least 149 prompts with zero new failures.

## Fixed budgets and the oracle

The oracle picks the smallest passing budget for each utterance. No predictor can beat it.

| policy | failure rate | mean NFE | NFE saved | eager RTF saved |
|---|---|---|---|---|
| fixed_nfe_4 | 27.8% | 4.0 | 87.5% | 80.0% |
| fixed_nfe_8 | 33.3% | 8.0 | 75.0% | 68.6% |
| fixed_nfe_16 | 22.2% | 16.0 | 50.0% | 45.7% |
| fixed_nfe_32 | 0.0% | 32.0 | 0.0% | 0.0% |
| oracle | 0.0% | 7.3 | 77.1% | 70.5% |

## Calibrators (cross-fitted by prompt)

Raw model output: Brier 0.163, ECE 0.122 (in-sample, all budgets pooled). Lower is better for both. The table scores each calibrator on prompts it did not see.

| method | scope | Brier | log loss | ECE | rec. tau | failure | new failures | new (95% UB) | NFE saved | fallback |
|---|---|---|---|---|---|---|---|---|---|---|
| identity | shared | 0.163 | 0.482 | 0.122 | – | – | – | – | – | – |
| temperature | per_budget | 0.172 | 0.503 | 0.138 | – | – | – | – | – | – |
| temperature | shared | 0.164 | 0.488 | 0.116 | – | – | – | – | – | – |
| platt | per_budget | 0.160 | 0.474 | 0.058 | – | – | – | – | – | – |
| platt | shared | 0.164 | 0.491 | 0.135 | – | – | – | – | – | – |
| isotonic | per_budget | 0.173 | 0.735 | 0.124 | – | – | – | – | – | – |
| isotonic | shared | 0.162 | 0.629 | 0.054 | – | – | – | – | – | – |

## Selected policy

No threshold keeps the exact 95% upper bound on new failures at or below 2.0%. `policy.json` therefore sends every request to the fallback, set to the baseline NFE 32 (requested: 32). Every raw threshold is 1.0. The tradeoff below shows what a looser target would buy.


`policy.json` thresholds are in the model's raw output space. They are the calibrated tau mapped back through the calibrator, so the predictor applies them to its raw sigmoid outputs:

| NFE | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| raw threshold | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

A raw threshold of 1.0 turns that budget off in practice.

## Tradeoff for `platt__per_budget`

Pareto front over the threshold sweep (lower failure, more NFE saved). Thresholds that give the same decisions are merged. Full sweep: `<method>__<scope>/sweep.csv`.

| tau | failure | new failures | new (95% UB) | NFE saved | fallback | mean NFE |
|---|---|---|---|---|---|---|
| 0.500–0.660 | 27.8% | 10 | 42.5% | 87.5% | 0.0% | 4.0 |
| 0.770–0.790 | 19.4% | 7 | 33.4% | 25.0% | 0.0% | 24.0 |
| 0.800–0.830 | 8.3% | 3 | 20.2% | 8.3% | 0.0% | 29.3 |
| 0.840–0.960 | 0.0% | 0 | 8.0% | 0.0% | 0.0% | 32.0 |
| 0.970–0.999 | 0.0% | 0 | 8.0% | 0.0% | 100.0% | 32.0 |

## How to read this

- Every number comes from cross-fitted (out-of-fold) probabilities, split by prompt. The threshold is still tuned on the same prompts, so expect the held-out result to be a little worse. Nishant's held-out comparison is the final check.
- Bootstrap intervals resample prompts, not clips, because clips of one prompt are not independent. The selection uses the exact bound on new failures instead, because a bootstrap bound is 0 whenever no failure is seen.
- RTF savings use the eager-path fit RTF = 0.35 + 0.117 x NFE (quality-evals PHASE2_RESULTS.md). The optimized path has a different fit.
- One generation per (prompt, NFE): a pass/fail at one NFE is one random draw.
- The labels compare every NFE with one NFE 32 sample, so NFE 32 passes by construction.
- 36 prompts only. Calibration, threshold choice and evaluation all use the same 36 prompts (cross-fitted).
