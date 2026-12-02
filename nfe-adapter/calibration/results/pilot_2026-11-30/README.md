# Pilot calibration run (2026-11-30)

> **Pilot.** 16 reviewed patch contexts in 5 prompt families, from development holdouts that were
> already used to choose the model. It replaces a guessed threshold with measured evidence, but it is
> far too small to prove a quality target. Do not ship these numbers as validated.

## Inputs

| | |
|---|---|
| Predictions | Held-family pass probabilities of the v3 patch-state ensemble (text + PCA4 hidden state, mean of three MLPs), from `rababb/feature/nfe-predictor-training` @ `19adf3a`, `docs/results/patch_state_demo_2026_11_30/evidence/held_family_error_analysis.json` |
| Labels | Human listening, `rababb-human-listening-initial-test-v1` and `...-focused-initial-v1` (initial, not team-approved) |
| Conversion | `scripts/convert_heldout_predictions.py`: 19 contexts → 16 kept (3 lack probabilities for some budgets; see `convert.json`) |
| Setting | Budgets 4/8/16/32, fallback and baseline NFE 32, independent per-patch rule, no switch cost, 5 family folds |

Each context is an **isolated intervention**: one patch runs at the candidate NFE and every other patch
stays at NFE 32. So "NFE saved" below is for the changed patch only, not for whole utterances.

## Findings

1. **No threshold can be shown safe yet.** With 5 families, the smallest possible 95% bound on new
   failures is 45%. The 2% target needs at least 149 families, so the run correctly writes an
   always-NFE-32 policy (`run/policy.json`).
2. **Calibration does not help yet.** On families they did not see, all six calibrators score a worse
   Brier than the raw output (raw 0.185; best calibrator 0.198). Five families are too few to fit one.
   Use the raw probabilities for now.
3. **On raw probabilities, every threshold from 0.89 to 0.95 gives the same choices:** 0 failures in
   16 contexts, and 25% fewer NFEs on the changed patch (mean NFE 24). At 0.88 and below, 2 failures
   appear. So Rababb's preset 0.95 sits inside the observed safe range with some margin, and 0.89 is its
   edge. His own check at 0.95 (19 contexts) also had 0 failures and mean target NFE 24.4.
4. The labels show some noise: 2 of 16 contexts pass at a lower NFE and fail at a higher one.

## Tradeoff (raw probabilities)

| tau (raw) | failure | new failures | NFE saved (changed patch) | mean NFE | chosen NFE counts (4/8/16/32) |
|---|---|---|---|---|---|
| 0.5 | 25.0% | 4 | 65.6% | 11.0 | 8/2/4/2 |
| 0.6 | 12.5% | 2 | 50.0% | 16.0 | 6/1/4/5 |
| 0.7 | 12.5% | 2 | 48.4% | 16.5 | 6/0/5/5 |
| 0.8 | 12.5% | 2 | 32.0% | 21.8 | 3/0/5/8 |
| 0.88 | 12.5% | 2 | 31.2% | 22.0 | 2/1/5/8 |
| 0.89 | 0.0% | 0 | 25.0% | 24.0 | 2/1/3/10 |
| 0.95 | 0.0% | 0 | 25.0% | 24.0 | 2/1/3/10 |
| 0.97 | 0.0% | 0 | 17.2% | 26.5 | 2/0/2/12 |
| 0.99 | 0.0% | 0 | 14.1% | 27.5 | 2/0/1/13 |
| 0.999 | 0.0% | 0 | 6.2% | 30.0 | 0/0/2/14 |
Full sweep: `run/identity__shared/sweep.csv`. Report: `run/report.md`.

## Recommendation for now

- Keep the threshold at **0.95** on the raw output, with fallback NFE 32. The data supports it but
  cannot certify it.
- Do not add a calibration step until there are more families.

## What the next run needs

- More reviewed families: about 150 for a 2% target.
- Probabilities for **every** budget in every context, even where no label exists (3 contexts were
  dropped here for missing ones).
- An untouched test set: these folds were already used to choose the model.
- Full-utterance runs to measure real savings and switching, not isolated patches.

Reproduce (from `nfe-adapter/calibration`):

```bash
git show origin/rababb/feature/nfe-predictor-training:nfe-predictor-training/docs/results/patch_state_demo_2026_11_30/evidence/held_family_error_analysis.json > runs/pilot/held_family_error_analysis.json
python scripts/convert_heldout_predictions.py --source runs/pilot/held_family_error_analysis.json --out runs/pilot/predictions.csv
python -m nfe_calibration run --predictions runs/pilot/predictions.csv --out runs/pilot/target2 \
    --budgets 4,8,16,32 --fallback 32 --baseline 32 --lookaheads 1 --switch-factor 0 --objective saved_eager \
    --folds 5 --n-boot 2000 --provenance results/pilot_2026-11-30/provenance.json --policy-version calib-pilot-2026-11-30
```
