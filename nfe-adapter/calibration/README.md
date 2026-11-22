# nfe-adapter/calibration

Calibrates the shared NFE predictor's pass probabilities, then picks the thresholds and the fallback
budget that go into the predictor bundle's `policy.json`. Owner: Eric. Status: **draft**.

- The pipeline runs end to end and is tested.
- The real inputs do not exist yet: no trained model (Rababb, Shivani), no agreed labels (Arush,
  Atharv) and no fixed splits (Nick). Until they land, `results/interim_2026-11-21/` runs it on the
  archived NFE sweep with **provisional labels** and a **stand-in model**. Read that folder's README
  before you quote any number from it.

## Where it sits

```
text ──► features ──► model: raw pass probability per budget             (Rababb, Shivani, Eason)
                            │
              validation predictions + labels (this package's input)    (labels: Arush, Atharv; splits: Nick)
                            ▼
         calibrate ──► sweep thresholds ──► policy.json + report.md      (this package)
                                                │
                     nfe-adapter/predictor: smallest budget whose p ≥ its threshold, else fallback   (Tony)
```

## What it does

1. **Calibrates** the raw probabilities with four methods, each fitted once for all budgets pooled
   (`shared`) or once per budget (`per_budget`):
   - `identity`: no change (the reference to beat)
   - `temperature`: $q = \sigma(\mathrm{logit}(p) / T)$
   - `platt`: $q = \sigma(a \cdot \mathrm{logit}(p) + c)$, with $a > 0$
   - `isotonic`: a non-decreasing step function (PAV)

   Every method is scored **out of fold**: K folds split by prompt, so no prompt is scored by a
   calibrator that saw it. Scores: Brier, log loss, ECE, reliability table.
2. **Sweeps one shared threshold** $\tau$ on the calibrated probabilities. For each $\tau$ it reports
   the failure rate, the excess failure over the fixed baseline NFE, NFE saved, eager RTF saved,
   fallback rate and the chosen-NFE counts. Bootstrap intervals (95%) resample **prompts**, because
   clips of one prompt are not independent.
3. **Picks** the $\tau$ that saves the most NFE, while the exact one-sided 95% upper bound on
   **new failures** stays at or below `--max-new-failure` (default 2%). If no $\tau$ qualifies, it
   writes a policy that always falls back.
4. **Exports** `policy.json` in the exact schema `nfe-adapter/predictor` reads, plus
   `calibration.json` (the record behind it) and `report.md`.

### Definitions

| term | meaning |
|---|---|
| failure | the label at the chosen budget is 0 (fail) |
| baseline NFE | the fixed budget that runs today without a predictor (`--baseline`, default: the largest budget). Savings **and** excess failure are measured against it. |
| excess failure | policy failure rate − failure rate of running everything at the baseline NFE |
| new failure | an utterance that fails at the chosen budget but passes at the baseline NFE: the harm of adapting |
| new-failure bound | exact one-sided 95% Clopper–Pearson upper bound on the share of **prompts** with a new failure. This is the selection rule. |
| NFE saved | $1 - \sum \mathrm{NFE}_\text{chosen} / \sum \mathrm{NFE}_\text{baseline}$. DiT evaluations scale with NFE. |
| eager RTF saved | the same with $\mathrm{RTF} = 0.35 + 0.117 \cdot \mathrm{NFE}$ (eager-path fit, `quality-evals/speaker_sim/PHASE2_RESULTS.md`) |
| oracle | the smallest passing budget per utterance. No predictor can beat it. |

Two choices keep the rule honest:
- Quality is measured against the baseline, not the fallback. Against the fallback, a weak fallback
  (say NFE 10) would look safe while it fails more often than today's NFE 32.
- The bound is exact, not bootstrap. A bootstrap bound is 0 whenever no failure is seen, but zero
  new failures in 36 prompts only bounds the rate at 8.0%. To show ≤ 2%, at least 149 prompts must
  show zero new failures (`stats.prompts_needed`). The bound counts prompts, not clips, so it stays
  valid when one prompt has several seeds.

## How the thresholds reach the predictor

The predictor package applies thresholds to the model's **raw** sigmoid outputs and has no
calibration stage. Every calibrator here is non-decreasing, so it has an exact inverse:

$$x \ge r_b \iff \mathrm{cal}_b(x) \ge \tau, \qquad r_b = \mathrm{cal}_b^{-1}(\tau)$$

`policy.json` therefore carries the raw-space thresholds $r_b$, one per budget. The predictor makes
the same decisions as $\tau$ on calibrated probabilities, with no code change.
`tests/test_export.py` checks this for every method, and checks it against
`nfe_predictor.policy.Policy` when that package is installed.

A raw threshold of `1.0` turns a budget off in practice: no raw output below 1.0 reaches it.

## Answers to the predictor README's open questions

- **Monotonicity:** the policy does **not** need to force non-decreasing probabilities. With one
  shared threshold, the running maximum over budgets never changes which budget is chosen
  (`policy.running_max`, tested in `tests/test_policy.py`). Use it for reporting only.
- **Values:** budgets, thresholds and fallback come from `report.md` once real predictions exist.
  The interim numbers are not for production.

## Input: validation predictions

One CSV row per (utterance, budget). The training side writes it from the **validation** split, with
the raw model output, before any calibration:

```
prompt_id,seed,nfe,p_pass,label
p001,42,4,0.83,1
p001,42,8,0.91,1
```

- Every (`prompt_id`, `seed`) needs one row for every budget.
- `p_pass` in [0, 1]; `label` 0 or 1 (the agreed quality label).
- Other columns are ignored. Full contract: `src/nfe_calibration/data.py`.

## Usage

```bash
pip install -e 'nfe-adapter/calibration[test]'
pytest nfe-adapter/calibration/tests

cd nfe-adapter/calibration
python -m nfe_calibration run --predictions PREDS.csv --out runs/NAME \
    --fallback 32 --policy-version calib-v1 [--budgets 4,8,16,32] [--baseline 32] \
    [--max-new-failure 0.02] [--provenance provenance.json]
```

`--provenance` merges a JSON file (model version, label version, dataset manifest, git SHA) into
`calibration.json` and the report header.

Outputs in `runs/NAME/` (ignored by Git; copy a run into `results/` to keep it):

| file | content |
|---|---|
| `report.md` | the tradeoff: data, fixed budgets and oracle, calibrators, selected policy, Pareto front |
| `policy.json` | for the bundle |
| `calibration.json` | method, parameters, $\tau$, raw thresholds, expected metrics, provenance |
| `summary.csv` | one row per method × scope |
| `baselines.csv` | every fixed NFE and the oracle |
| `<method>__<scope>/` | `sweep.csv` (every $\tau$), `reliability.csv`, `metrics.json` |

### Interim run (provisional labels, stand-in model)

```bash
cd nfe-adapter/calibration
python -m nfe_calibration labels --clips ../../quality-evals/speaker_sim/results/watai_exp/clips.csv \
    --out runs/interim/labels.csv
python scripts/interim_standin.py --labels runs/interim/labels.csv \
    --prompts ../../quality-evals/wer_cer/prompts/benchmark_prompts_v1.json \
    --out runs/interim/predictions.csv
python -m nfe_calibration run --predictions runs/interim/predictions.csv --out runs/interim/all9_fb32
```

- `labels` writes **provisional** labels (`provisional-v0`): pass if WER ≤ WER(NFE 32) + 0.05 and
  SIM ≥ SIM(NFE 32) − 0.02, same prompt. This is a placeholder, not the team's quality definition.
- `scripts/interim_standin.py` is a **stand-in** model: per-budget logistic regression on text-only
  features, out of fold. It only makes predictions in the input format.

## Layout

- `src/nfe_calibration/`
  - `data.py`: input contract, loading and checks
  - `calibrators.py`: the four methods, their exact raw-space inverses, shared or per budget
  - `metrics.py`: Brier, log loss, ECE, reliability table
  - `policy.py`: the decision rule (same as the predictor), offline evaluation, cost models, oracle
  - `sweep.py`: prompt-grouped folds, cross-fitting, threshold sweep with bootstrap, recommendation
  - `stats.py`: exact binomial (Clopper–Pearson) bounds
  - `export.py`: `policy.json` (validated like the predictor's loader)
  - `labels.py`: provisional labels from the archived sweep
  - `runner.py`, `report.py`, `__main__.py`: one experiment, its report, the CLI
- `scripts/interim_standin.py`: stand-in model for the interim run
- `tests/`: no GPU, no model; numpy and pytest only
- `results/`: committed runs

## Open questions for the team

- **Labels (Arush, Atharv):** with one generation per prompt and NFE, the provisional labels are
  mostly noise: in the interim data, 20 of 36 prompts pass at some NFE and then fail at a larger
  one. A text-only model cannot predict that. Labels need several seeds per cell (for example, pass
  if most seeds pass), and a reference that is not one noisy NFE 32 sample.
- **Dataset (Nick):** several seeds per (prompt, NFE), and a validation split by prompt that training
  never sees. Nishant's held-out set must also stay unseen by this calibration.
- **Fallback budget:** the interim data cannot tell NFE 10, 16 or 32 apart as a safe fallback. Decide
  it on the real labels, against the baseline.
- **Target:** is "new failures in at most 2% of prompts (95% upper bound)" the right quality bar? It
  needs at least 149 validation prompts; the current clean set has 36.
- **Budgets above the fallback:** with fallback 16, should NFE 20–32 still be choosable? The
  predictor allows it today.
