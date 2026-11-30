# Initial human-reviewed model and feature experiments

Run date: 2026-11-29 (America/Toronto). These are real CPU fits on actual partial listening reviews, not synthetic quality labels. Final quality-team protocol approval and final model selection are outstanding.

## Data and target

The source is `listening_reviews (5).csv`, exported under `rababb-human-listening-initial-test-v1`: **27 Pass, 2 Fail, 259 unknown outcomes**, from 288 measured observations. Thirty rows have listening reviews, including one explicit Unknown; 258 remain unreviewed. Nine patch comparisons in two prompt families have known labels. The source dataset and exact evidence are in [the initial handoff](../datasets/patch_pilot_v1/initial_handoff/README.md).

The target is an independent probability of passing the recorded quality criteria at each NFE budget, conditioned on prompt features and zero-based patch index. Budgets are 4/6/8/10/12/16/20/24/32; only 4/8/16/32 have measured outcomes. Unknown targets are masked, not converted to passes or failures. The base input order is character count, word count, punctuation count, digit count, average word length, patch index.

Hidden TTS/LLM tensors are not inputs in this dataset. Incoming-state and noise hashes prove matched comparisons; they are not hidden-state vectors. The optional static embedding below represents input text and is available before audio generation. Future hidden-state experiments require separately captured pre-patch tensors and corresponding inference access.

## Training and feature comparison

The existing MLP (input -> 64 -> 32 -> nine logits), ReLU, dropout 0.1, Adam, masked BCE and seeded loader were reused. All runs used 20 epochs, seeds 42/43/44 and one CPU Torch thread. There are **42 saved models**: 18 train-only fits across six recipes and 24 exploratory leave-one-family-out fits across four recipes. Six additional same-machine repeat fits produced identical weights. Every saved model passed frozen-feature and NumPy/Torch probability checks.

The canonical shared CPU smoke run decreased training loss from 0.697439 to 0.539242. This is training loss, not validation accuracy.

For the exploratory holdouts, one prompt family is trained and the other is evaluated, then their roles are reversed. Normalization and feature fitting use training examples only. The existing trainer selects an epoch using **training loss only**; the held-out family never selects epochs or thresholds. These two folds are not an independent train/validation/test benchmark. No final model or calibrated policy is selected.

Brier score measures squared probability error; lower is better. Values below aggregate the 29 known outcomes once per seed across both folds. Seed standard deviation measures initialization variation, not statistical confidence.

| Feature recipe | Inputs incl. patch index | Exploratory Brier mean +/- seed std | Full feature + normalization + NumPy forward p50 / p95 ms |
| --- | --- | --- | --- |
| `text5` | 6 | 0.070574 +/- 0.005934 | 0.0417 / 0.0499 |
| `rich` | 11 | 0.223328 +/- 0.012520 | 0.0644 / 0.0748 |
| `text5+rich` | 16 | 0.099206 +/- 0.026155 | 0.0822 / 0.0995 |
| `pca1(text5+rich)` | 2 | Not evaluated: one training text per fold | 0.0825 / 0.0962 |
| `potion8m` | 257 | 0.230295 +/- 0.016453 | 0.1520 / 0.2046 |
| `pca1(potion8m.raw)` | 2 | Not evaluated: one training text per fold | 0.1359 / 0.1888 |

The constant-always-Pass baseline has Brier 0.068966 on these same known outcomes and misses both failures. The per-budget Laplace-smoothed baseline fitted only to each training fold has Brier 0.100533. The basic model predicts Pass for both failures at probability threshold 0.5 in all three exploratory seeds. These results do not establish successful failure detection or a benefit from the richer features.

PCA1 recipes were fitted only in train-only runs with two distinct texts. They were skipped in family holdouts because one training text has zero centered text variance. PCA4 is not identifiable from these two distinct texts. The optional 256-dimensional static embedding is `minishlab/potion-base-8M` at revision `bf8b056651a2c21b8d2565580b8569da283cab23` (MIT); all download hashes are pinned. Its tokenizer matched the reference `tokenizers` library on all 12 pilot prompts plus four edge cases, in a separate dependency environment. No extra package was added to the pinned CPU environment.

An actual numerical issue was fixed in `fit_standardizer`: identical decimal training values could have a tiny nonzero NumPy standard deviation due to rounding. Exact constant columns now receive scale 1. This prevents extreme held-out embedding inputs; a regression test covers the case. Earlier local prototype results were retained and superseded by this corrected run.

## Failure analysis

- Both human failures occur for p001, seed 43, target patch 0: NFE 8 ("Weird sound") and NFE 16 ("Bad ending"). NFE 4 and 32 passed in the same matched context. Independent output heads preserve this non-monotonic evidence; higher NFE is not forced to have a higher label.
- At p001 patch 0, NFE 16 passed for seed 42 but failed for seed 43. All six predictor inputs are identical. A deterministic text/patch predictor must return the same probability for both; adding text embeddings cannot distinguish these random outcomes. This is an empirical ambiguity, not a population error bound.
- The ASR/signal screen passed both heard failures. Across the full pilot it screens 264 outcomes as pass and leaves 24 unknown, but those results do not fill missing listening labels. Pronunciation-oriented scores miss some audible artifacts and bad endings.
- All 288 recorded audio pairs were audited again against 240 original WAVs, waveform hashes, generation identities and matching state/noise/prefix traces. Signal metrics for every row are published separately in [the automatic audit](results/partial_review_csv5_automatic_audit.jsonl). Those metrics are output diagnostics, not predictor inputs or new human reviews.

## Observed failures versus emitted compute

Each budget below has 72 isolated target-patch interventions across the full collection. The quality counts use only actual listening labels and retain every unknown. Compute savings use the sum of **all emitted patch NFEs** in each candidate versus its paired fixed-32 reference, including downstream length changes.

| Target NFE | Human Pass / Fail / Unknown | Summed emitted-NFE saving across full utterances |
| --- | --- | --- |
| 4 | 9 / 0 / 63 | 3.421% |
| 8 | 6 / 1 / 65 | 3.568% |
| 16 | 5 / 1 / 66 | 2.590% |
| 32 | 7 / 0 / 65 | 0.000% |

Dropping one target patch from 32 to 4 reduces that patch budget by 87.5%, but the observed aggregate utterance NFE reduction is only about 3.4%. These are measured evaluation counts, not GPU wall-clock speedups. Collection times contain compilation/cache effects, and chaining low-NFE choices would change later contexts. Sparse reviews cannot establish overall quality failure rates.

## Overhead and Tony handoff

Timing uses warm batch-one Windows CPU execution over all 72 prompt/patch contexts, 1,000 repetitions per component, with feature fitting frozen on the reviewed training subset. The basic recipe has the lowest full-extraction overhead here and already matches the canonical inference schema. Cached prompt features avoid re-extracting text for each patch. These measurements support using the canonical text5 bundle for **integration experiments**, not quality-based final selection.

The canonical seed-42 CPU model, NPZ weights and preprocessing are saved locally in `artifacts/partial-review-smoke-csv5-v1/`. The integration ZIP is `Tony_Initial_NFE_Integration_csv5.zip`, also copied to Rababb's Downloads. Binary weights and audio are not in Git. Tony must receive that separate package to use the already saved weights; a clone can instead regenerate them with the CPU smoke command.

Tony numerical/feature parity passed 288 cases against adapter revision `876d3d66eb47570f996d36d54e7d121973d39dc6`; maximum probability difference was 1.92e-07. Same-machine baseline retraining was bitwise identical. This verifies numerical compatibility only. The live patch worker and a serving policy are not integrated; deployment-ready stays false and there is no `policy.json`.

## Reproduce

Use [CPU_SETUP.md](../CPU_SETUP.md) and Python 3.11 with the pinned CPU requirements. From `nfe-predictor-training/`, Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe scripts/train_partial_review_smoke.py --output artifacts/partial-review-smoke-new
.\.venv\Scripts\python.exe -m experiments.partial_review --observations datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl --output artifacts/partial-feature-study-new
```

For the optional pinned embedding comparison:

```powershell
.\.venv\Scripts\python.exe scripts/download_static_features.py --output artifacts/potion-base-8M
.\.venv\Scripts\python.exe -m experiments.partial_review --observations datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl --output artifacts/partial-feature-embedding-new --features "text5,rich,text5+rich,pca1(text5+rich),potion8m,pca1(potion8m.raw)" --static-embeddings potion8m=artifacts/potion-base-8M
```

On macOS, replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python`. These commands do not require CUDA, dots.tts or audio. The separate read-only audio audit requires the original review package:

```powershell
.\.venv\Scripts\python.exe -m experiments.partial_review_audit --observations datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl --audio-root "PATH_TO_REVIEW_FOLDER" --output artifacts/partial-audio-audit-new
```

All output directories must be new. Saved models include weights, feature recipes, normalization, training histories, family assignments, predictions, source and code hashes, package versions, supported-head coverage and scope flags. The run uses the existing model/trainer; there is no second training framework.

Exact installed CPU versions: Python 3.11.0, Torch 2.8.0+cpu, NumPy 2.2.6, pytest 8.4.2, SoundFile 0.13.1. macOS wheel compatibility was reviewed, but no Mac execution is claimed. Cross-platform bit-for-bit identity is not guaranteed.

Windows verification: **194 passed, 0 failed, 3 optional skipped**. The suite
includes synthetic training fixtures, actual review/hash checks, deterministic
CPU smoke runs, family separation, frozen-feature/NumPy export checks and the
constant-decimal normalization regression.

## What remains

The engineering artifacts and initial experiments are available. A final quality-selected model and independent quality-versus-compute validation remain outstanding. Reviewed outcomes from diverse independent prompt families, failures across more than one context, actual quality-protocol approval and a frozen evaluation plan are needed. Live patch-worker integration/calibration remains a separate step for Tony. No missing reviews or approvals have been fabricated.

Full machine-readable findings: [results/partial_review_csv5_v1.json](results/partial_review_csv5_v1.json).
