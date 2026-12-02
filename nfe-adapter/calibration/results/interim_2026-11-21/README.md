# Interim calibration run (2026-11-21)

> **Interim.** Provisional labels and a stand-in model. These runs test the pipeline and show what the
> current data can and cannot support. Do not put these thresholds into a production bundle.

## Inputs

| | |
|---|---|
| Data | `quality-evals/speaker_sim/results/watai_exp/clips.csv`, run `xvector_4090`, short + medium prompts (the clean subset): 36 prompts × 9 NFE values, seed 42 only |
| Labels | `provisional-v0` (`labels.csv`): pass if WER ≤ WER(NFE 32) + 0.05 and SIM ≥ SIM(NFE 32) − 0.02, same prompt. A placeholder, not the team's definition. |
| Model | **Stand-in** (`predictions.csv`, `scripts/interim_standin.py`): per-budget L2 logistic regression on text-only features, out of fold over 6 prompt folds. Not the team's MLP. |
| Code | commit `fa1cb2f` on branch `nfe-calibration` |
| Rule | max NFE saved, while the exact one-sided 95% bound on the share of prompts with a new failure (fails at the chosen NFE, passes at NFE 32) is ≤ target. Savings and quality are measured against fixed NFE 32. |

## Runs

| folder | budgets | fallback | target | decision | NFE saved | new failures (95% UB) |
|---|---|---|---|---|---|---|
| `all9_fb32` | all 9 | 32 | 2% | always NFE 32 | 0% | – |
| `all9_fb16` | all 9 | 16 | 2% | always NFE 32 | 0% | – |
| `all9_fb10` | all 9 | 10 | 2% | always NFE 32 | 0% | – |
| `four_fb32` | 4, 8, 16, 32 | 32 | 2% | always NFE 32 | 0% | – |
| `explore_target10_fb32` | all 9 | 32 | 10% | adaptive, platt/shared, τ = 0.87 | 1.0% | 0 (8.0%) |
| `explore_target10_fb16` | all 9 | 16 | 10% | adaptive, platt/shared, τ = 0.87 | 1.0% | 0 (8.0%) |
| `explore_target10_fb10` | all 9 | 10 | 10% | adaptive, temperature/shared, τ = 0.94 | 22.9% | 0 (8.0%) |

Each folder has `report.md` (start there), `policy.json`, `calibration.json`, `summary.csv`,
`baselines.csv` and one sub-folder per calibrator.

## Findings

1. **The 2% target cannot be shown with 36 prompts.** Zero new failures in 36 prompts only bounds
   the rate at 8.0% (95%). To show ≤ 2%, at least 149 validation prompts must show zero new
   failures. So every 2% run correctly writes an always-NFE-32 policy.
2. **The provisional labels are mostly noise.** 20 of 36 prompts pass at some NFE and then fail at a
   larger one. Failures do not fall as NFE rises (NFE 4: 10, NFE 10: 7, NFE 24: 6, NFE 32: 0 by
   construction). This matches `quality-evals/speaker_sim/PHASE2_RESULTS.md`: on this set, WER does
   not depend on NFE, and SIM drops only about 0.013 at NFE 4.
3. **Text features carry no signal for these labels.** Out of fold, the stand-in scores Brier 0.172,
   worse than predicting each budget's pass rate (0.166). Its AUC is below 0.5 at every budget. A
   better model will not fix this; better labels can.
4. **The oracle gap is large but not real.** The oracle (smallest passing NFE per prompt) saves 82%
   NFE with 0 failures. Most of that gap comes from noisy labels, not from prompts that truly need
   fewer steps.
5. **Calibration itself works.** Out of fold, isotonic/shared cuts ECE from 0.093 (raw) to 0.020, and
   Platt/shared to 0.045. Per-budget fits do worse (ECE 0.053–0.118), because each budget has only
   36 points. With little data, use a shared calibrator.
6. **`explore_target10_fb10` is not a real saving.** It sends 24 prompts to NFE 32 and 12 to the
   fallback NFE 10, and all 12 happen to pass at NFE 10. That is luck on noisy labels with a
   threshold tuned on the same prompts. It is also backwards: the fallback is cheaper than most
   choices.

## What the next run needs

- **Labels (Arush, Atharv):** several seeds per (prompt, NFE), and a pass rule on the seed average
  or majority, against a reference that is not one NFE 32 sample.
- **Data (Nick):** about 150+ validation prompts for a 2% target, split by prompt. Long prompts need
  `max_generate_length=500`, so that they are not cut off.
- **Model (Rababb, Shivani):** validation predictions as `prompt_id,seed,nfe,p_pass,label` (raw
  sigmoid output, before calibration).

Rerun: see `nfe-adapter/calibration/README.md`, section "Interim run".
