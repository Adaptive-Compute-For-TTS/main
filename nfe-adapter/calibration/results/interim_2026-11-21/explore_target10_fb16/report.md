# NFE predictor calibration: calib-v0-interim-explore

> **INTERIM: provisional labels and a stand-in model. Do not use these thresholds in production.**

|  |  |
|---|---|
| Created | 2026-11-21 |
| Predictions | runs/interim/predictions.csv |
| Model | STAND-IN: per-budget L2 logistic regression on text-only features, out of fold over 6 prompt folds (scripts/interim_standin.py). Not the team's MLP. |
| Labels | provisional-v0: pass if WER <= WER(NFE 32) + 0.05 and SIM >= SIM(NFE 32) - 0.02, same prompt (nfe_calibration.labels). Not the team's quality definition. |
| Code | fa1cb2f |

## Data

36 utterances from 36 prompts, seeds [42]. Budgets: [4, 6, 8, 10, 12, 16, 20, 24, 32]. Fallback NFE 16; savings are against running every utterance at NFE 32, which is also the quality reference for excess failure.

| NFE | 4 | 6 | 8 | 10 | 12 | 16 | 20 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| pass rate | 72.2% | 69.4% | 66.7% | 80.6% | 83.3% | 77.8% | 77.8% | 83.3% | 100.0% |
| failures | 10 | 11 | 12 | 7 | 6 | 8 | 8 | 6 | 0 |

- Utterances with no passing budget: 0.
- Utterances that pass at some NFE and then fail at a larger one: 20 of 36. Many of these mean the labels are noisy (one generation per cell), and a text-only model cannot predict noise.
- With 36 prompts, the best possible 95% upper bound on new failures (zero seen) is 8.0%. To show <= 10.0% needs at least 29 prompts with zero new failures.

## Fixed budgets and the oracle

The oracle picks the smallest passing budget for each utterance. No predictor can beat it.

| policy | failure rate | mean NFE | NFE saved | eager RTF saved |
|---|---|---|---|---|
| fixed_nfe_4 | 27.8% | 4.0 | 87.5% | 80.0% |
| fixed_nfe_6 | 30.6% | 6.0 | 81.2% | 74.3% |
| fixed_nfe_8 | 33.3% | 8.0 | 75.0% | 68.6% |
| fixed_nfe_10 | 19.4% | 10.0 | 68.8% | 62.9% |
| fixed_nfe_12 | 16.7% | 12.0 | 62.5% | 57.2% |
| fixed_nfe_16 | 22.2% | 16.0 | 50.0% | 45.7% |
| fixed_nfe_20 | 22.2% | 20.0 | 37.5% | 34.3% |
| fixed_nfe_24 | 16.7% | 24.0 | 25.0% | 22.9% |
| fixed_nfe_32 | 0.0% | 32.0 | 0.0% | 0.0% |
| oracle | 0.0% | 5.7 | 82.3% | 75.3% |

## Calibrators (cross-fitted by prompt)

Raw model output: Brier 0.172, ECE 0.093 (in-sample, all budgets pooled). Lower is better for both. The table scores each calibrator on prompts it did not see.

| method | scope | Brier | log loss | ECE | rec. tau | failure | new failures | new (95% UB) | NFE saved | fallback |
|---|---|---|---|---|---|---|---|---|---|---|
| identity | shared | 0.172 | 0.524 | 0.093 | 0.930 | 0.0% | 0 | 8.0% | 1.0% | 0.0% |
| temperature | per_budget | 0.184 | 0.552 | 0.118 | 0.960 | 0.0% | 0 | 8.0% | 0.0% | 0.0% |
| temperature | shared | 0.174 | 0.526 | 0.083 | 0.910 | 0.0% | 0 | 8.0% | 1.0% | 0.0% |
| platt | per_budget | 0.169 | 0.515 | 0.053 | 0.960 | 0.0% | 0 | 8.0% | 0.0% | 0.0% |
| platt | shared | 0.169 | 0.520 | 0.045 | 0.870 | 0.0% | 0 | 8.0% | 1.0% | 0.0% |
| isotonic | per_budget | 0.181 | 0.781 | 0.101 | – | – | – | – | – | – |
| isotonic | shared | 0.167 | 0.503 | 0.020 | 0.999 | 0.0% | 0 | 8.0% | 0.0% | 0.0% |

## Selected policy

`platt__shared` at calibrated tau = 0.870. Target: new failures (fail at the chosen NFE, pass at fixed NFE 32) in at most 10.0% of prompts, exact one-sided 95% upper bound.

|  |  |
|---|---|
| failure rate | 0.0% (95% CI 0.0%–0.0%) |
| fixed NFE 32 failure rate | 0.0% |
| excess failure | 0.0% (bootstrap 95% UB 0.0%) |
| new failures | 0 clips in 0 prompts (exact 95% UB 8.0% of prompts) |
| NFE saved | 1.0% (95% CI 0.0%–3.1%) |
| eager RTF saved | 1.0% |
| fallback rate | 0.0% |
| mean NFE | 31.7 |
| chosen NFE counts | 4: 0, 6: 0, 8: 0, 10: 0, 12: 0, 16: 0, 20: 1, 24: 0, 32: 35 |

`policy.json` thresholds are in the model's raw output space. They are the calibrated tau mapped back through the calibrator, so the predictor applies them to its raw sigmoid outputs:

| NFE | 4 | 6 | 8 | 10 | 12 | 16 | 20 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| raw threshold | 0.9538 | 0.9538 | 0.9538 | 0.9538 | 0.9538 | 0.9538 | 0.9538 | 0.9538 | 0.9538 |

A raw threshold of 1.0 turns that budget off in practice.

## Tradeoff for `platt__shared`

Pareto front over the threshold sweep (lower failure, more NFE saved). Thresholds that give the same decisions are merged. Full sweep: `<method>__<scope>/sweep.csv`.

| tau | failure | new failures | new (95% UB) | NFE saved | fallback | mean NFE |
|---|---|---|---|---|---|---|
| 0.500–0.680 | 27.8% | 10 | 42.5% | 87.5% | 0.0% | 4.0 |
| 0.780 | 25.0% | 9 | 39.6% | 70.0% | 0.0% | 9.6 |
| 0.790 | 22.2% | 8 | 36.5% | 58.9% | 0.0% | 13.2 |
| 0.800 | 16.7% | 6 | 30.3% | 47.2% | 0.0% | 16.9 |
| 0.830 | 2.8% | 1 | 12.5% | 7.1% | 0.0% | 29.7 |
| 0.870 | 0.0% | 0 | 8.0% | 1.0% | 0.0% | 31.7 |
| 0.880 | 13.9% | 5 | 27.0% | 16.7% | 33.3% | 26.7 |

## How to read this

- Every number comes from cross-fitted (out-of-fold) probabilities, split by prompt. The threshold is still tuned on the same prompts, so expect the held-out result to be a little worse. Nishant's held-out comparison is the final check.
- Bootstrap intervals resample prompts, not clips, because clips of one prompt are not independent. The selection uses the exact bound on new failures instead, because a bootstrap bound is 0 whenever no failure is seen.
- RTF savings use the eager-path fit RTF = 0.35 + 0.117 x NFE (quality-evals PHASE2_RESULTS.md). The optimized path has a different fit.
- One generation per (prompt, NFE): a pass/fail at one NFE is one random draw.
- The labels compare every NFE with one NFE 32 sample, so NFE 32 passes by construction.
- 36 prompts only. Calibration, threshold choice and evaluation all use the same 36 prompts (cross-fitted).
