# nfe-adapter/calibration

Calibrates the shared NFE predictor's pass probabilities, then picks the thresholds, the fallback
budget and the switch-aware schedule that go into the predictor bundle's `policy.json`. Owner: Eric.
Status: **draft, patch level; first pilot run done, waiting on more reviewed families**.

- Works on **patch-level** data (the training spec `text5-plus-patch-index-v1`: one decision per audio
  patch) and on request-level data (one decision per utterance).
- Runs end to end and is tested, with synthetic data only. No reviewed `patch-nfe-v2` labels exist yet
  (Arush, Atharv), and the training side does not export validation predictions yet (Rababb, Shivani).
- **Pilot run on real data:** `results/pilot_2026-11-30/` uses Rababb's held-family predictions on
  16 reviewed patch contexts (5 families). Calibration does not help yet, and every raw threshold from
  0.89 to 0.95 gives 0 failures with 25% fewer NFEs on the changed patch. Too small to prove a target;
  read its README first.
- `results/interim_2026-11-21/` is an older **request-level** run (commit `fa1cb2f`) on the archived
  sweep, with provisional labels and a stand-in model. Read its README before you quote it.

## Where it sits

```
text + patch_index ──► features ──► model: raw pass probability per budget (9 heads)   Rababb, Shivani
                                         │
                validation predictions + reviewed patch labels (this package's input)  labels: Arush, Atharv
                                         ▼
   calibrate ──► sweep (schedule × threshold) ──► policy.json + report.md               this package
                                         │
   nfe-adapter/predictor: per patch, smallest budget whose p ≥ its threshold, else fallback   Tony
```

## What it does

1. **Calibrates** raw probabilities with `identity`, `temperature`, `platt` ($q = \sigma(a\,\mathrm{logit}(p) + c)$,
   $a > 0$) or `isotonic`, fitted once for all budgets (`shared`) or once per budget (`per_budget`).
   Fits use **known labels only**. Every method is scored **out of fold**, split by prompt family
   (Brier, log loss, ECE, reliability table).
2. **Sweeps** a shared threshold $\tau$ and a schedule:
   - `independent` (lookahead 1): each patch runs at its required level, the smallest budget with
     $q \ge \tau$ (else the fallback). This is the predictor's current per-patch rule.
   - `lookahead k`: drop the NFE only to a level that is safe for the next $k$ patches; when a patch
     needs more, rise to what the next $k$ patches need. Every patch still gets at least its required
     level. This is online: the model's inputs are the text and the patch index, so the predictor can
     score patches $i \dots i+k-1$ before patch $i$ runs.
   - `dp_reference`: the cheapest schedule for the chosen $\tau$ if the patch count were known in
     advance (it is not, because of EOS). A bound for comparison, not a rule to ship.
3. **Picks** the $(k, \tau)$ that saves the most compute (`--objective`, and more than 0), while a 95%
   bound on **new failures** stays at or below `--max-new-failure`. If nothing qualifies, it writes a
   policy that always runs the baseline NFE.
4. **Exports** `policy.json` (thresholds in raw output space, plus a `selection` block), and writes
   `calibration.json` and `report.md`.

### Why switches matter

On the optimized path (torch.compile + KV cache), the DiT cache holds one K/V copy per ODE step, so a new
NFE needs a new cache and a prefill of the whole history: about 8× a normal patch per switch (Tony,
`gpu-executor/docs/design/mixed-nfe-kv-cache.md`). A schedule that flipped NFE every patch was slower than
fixed NFE 32. On the eager path, switches are free. Cost here, in DiT steps:

$$\text{cost} = \sum_i b_i + s \sum_{\text{switches into } b} b$$

where $s$ is `--switch-factor` (default 8, optimized path; 0 for eager). The report gives both savings.

### Definitions

| term | meaning |
|---|---|
| baseline NFE | the fixed budget that runs today (`--baseline`, default: the largest). Savings and new failures are measured against it. |
| failure | the known label at the chosen budget is fail |
| new failure | a patch that fails at its chosen budget but passes at the baseline NFE (both known) |
| coverage | share of patches whose chosen label is known; unknown labels never count as a pass or a fail |
| `--bound family` | exact (Clopper–Pearson) 95% bound on the share of **families** with any new failure. Strict: one bad patch fails the whole family. Default for request-level data. |
| `--bound patch` | 95% family-bootstrap bound on the share of **patches** with a new failure, never below the exact zero-failure bound for the family count. Default for patch-level data. |

A bootstrap bound is 0 whenever no failure is seen, which is why both bounds have an exact floor. Zero
new failures in 36 families still only bounds the rate at 8.0%; a 2% target needs at least 149 families.

### What the offline evaluation cannot see

Patch labels are **counterfactual**: each is measured from a fixed preceding state, changing only that
patch's NFE (`nfe-predictor-training/docs/patch_dataset.md`). So the evaluation scores each patch's
choice alone. It cannot see how a low NFE early in an utterance changes later patches. A real-generation
check of the chosen policy is still needed.

## How the policy reaches the predictor

Every calibrator is non-decreasing, so it has an exact inverse: $x \ge r_b \iff \mathrm{cal}_b(x) \ge \tau$.
`policy.json` carries the raw-space thresholds $r_b$, so the predictor needs no calibration stage.
Checked against Tony's predictor package, including its patch-level dummy bundle: the per-patch decisions
match.

```json
{"policy_version": "calib-v1", "budgets": [4, 8, 16, 32], "thresholds": [0.97, 0.93, 0.88, 1e-09],
 "fallback_nfe": 32, "max_text_chars": 1000,
 "selection": {"rule": "lookahead", "lookahead_patches": 4}}
```

The predictor's loader reads only the keys it knows, so today it **ignores** `selection` and applies the
independent rule. To use the schedule, the worker needs one change when it calls the predictor per
patch: score patches $i \dots i+k-1$ and apply `schedule_lookahead` (`policy.py`, about 10 lines). This
is for Tony to agree.

## Input: validation predictions

One CSV row per (patch, budget), from the **validation** split, with the raw model output for every head:

```
prompt_family_id,prompt_id,speaker_id,seed,patch_index,nfe,p_pass,label
fam01,p001,spk0,42,0,4,0.83,1
fam01,p001,spk0,42,0,8,0.91,1
fam01,p001,spk0,42,1,4,0.40,
```

- Required: `prompt_id`, `seed`, `nfe`, `p_pass`, `label`. Optional: `prompt_family_id` (default
  `prompt_id`), `speaker_id` (default empty), `patch_index` (default 0 = request level).
- Every patch needs a probability for every budget. `label`: 1, 0, or empty / `null` (not measured),
  matching the training side's `PatchTarget.mask`. A prompt must belong to one family.
- Full contract: `src/nfe_calibration/data.py`.

A sketch for the training side (Rababb, Shivani). Names are placeholders for the validation split's
examples and their normalized feature matrix, in the same order:

```python
probs = torch.sigmoid(model(X_val))                        # [patches, 9], before any calibration
with open("val_predictions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["prompt_family_id", "prompt_id", "speaker_id", "seed", "patch_index", "nfe", "p_pass", "label"])
    for ex, p in zip(val_examples, probs):                 # ex: PatchTarget
        seed = ex.observations[0]["seed"]
        for j, b in enumerate(ex.budgets):
            w.writerow([ex.prompt_family_id, ex.prompt_id, ex.speaker_id, seed, ex.patch_index, b,
                        f"{float(p[j]):.6f}", int(ex.targets[j]) if ex.mask[j] else ""])
```

## Usage

```bash
pip install -e 'nfe-adapter/calibration[test]'
pytest nfe-adapter/calibration/tests

cd nfe-adapter/calibration
python -m nfe_calibration run --predictions val_predictions.csv --out runs/NAME --policy-version calib-v1 \
    [--fallback 32] [--baseline 32] [--budgets 4,8,16,32] [--lookaheads 1,2,3,4,6,8] \
    [--switch-factor 8] [--objective saved_optimized|saved_eager] [--bound auto|family|patch] \
    [--max-new-failure 0.02] [--provenance provenance.json]
```

`--budgets` serves a subset of the model's 9 heads (the predictor allows that). `--provenance` merges a
JSON file (model version, label protocol, dataset manifest) into `calibration.json` and the report.

Outputs in `runs/NAME/` (ignored by Git; copy a run into `results/` to keep it):

| file | content |
|---|---|
| `report.md` | data and label coverage, fixed budgets / oracle / DP reference, calibrators, selected policy, Pareto front |
| `policy.json` | for the bundle |
| `calibration.json` | method, parameters, schedule, $\tau$, raw thresholds, expected metrics, provenance |
| `summary.csv`, `baselines.csv` | one row per method × scope; fixed NFEs, oracle, DP reference |
| `<method>__<scope>/` | `sweep.csv` (every $k$ and $\tau$), `reliability.csv`, `metrics.json` |

## Layout

- `src/nfe_calibration/`
  - `data.py`: input contract (patch level, unknown labels, families)
  - `calibrators.py`: the four methods, their exact raw-space inverses, shared or per budget, masked fits
  - `metrics.py`: Brier, log loss, ECE, reliability table
  - `policy.py`: required levels, schedules (independent, lookahead, DP reference), cost with switches,
    patch-level evaluation, oracle
  - `sweep.py`: family-grouped folds, cross-fitting, (schedule × threshold) sweep, bounds, recommendation
  - `stats.py`: exact binomial (Clopper–Pearson) bounds
  - `export.py`: `policy.json` with the `selection` block, validated like the predictor's loader
  - `labels.py`, `scripts/interim_standin.py`: the old request-level interim run only
- `scripts/convert_heldout_predictions.py`: turns the training side's held-family predictions
  (`held_family_error_analysis.json`) into the input CSV
  - `runner.py`, `report.py`, `__main__.py`: one experiment, its report, the CLI
- `tests/`: numpy and pytest only; synthetic request-level and patch-level data
- `results/`: committed runs

## Open questions for the team

- **Labels (Arush, Atharv):** the `patch-nfe-v2` protocol, and how noisy one patch label is. With
  independent label noise, a long utterance almost always has some failing patch, so the family bar is
  very strict at patch level. Repeated measurements per (patch, NFE) would show the noise.
- **Data size (Nick, Rababb):** a 2% target needs at least 149 validation families.
- **Predictor (Tony):** agree the `selection` block, and the per-patch lookahead in the worker. Also:
  is $s = 8$ right for the GPU we will report on?
- **Target and baseline:** is a 2% new-failure bar on patches the right quality bar, against fixed NFE 32?
- **Error propagation:** how to check, on real generation, that early low-NFE patches do not hurt later ones.
