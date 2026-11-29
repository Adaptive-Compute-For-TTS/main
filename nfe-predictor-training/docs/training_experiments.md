# CPU predictor experiments and handoff

The baseline estimates one pass probability per candidate NFE for the next
audio patch. Its inputs are Shivani's five shared text features followed by
zero-based `patch_index`; its network is 6 -> 64 -> 32 -> 9, with ReLU, training
dropout 0.1, and masked BCE. Unknown labels are excluded from the loss.

`experiments.train_predictor` connects the existing `training.train.fit` baseline
and Afreed's feature-ablation implementation. It uses the same MLP, loss,
seeded loaders, family splits and train-only scaling. It introduces no new
training framework or GPU dependencies. Install the pinned CPU environment
using [CPU_SETUP.md](../CPU_SETUP.md) first.

## Current status

The repository contains the implementation, planning examples and synthetic
fixtures. No reviewed real patch observation JSONL was found in the checkout or
accessible shared project files as of 2026-11-29. A final model and a defensible
quality/speed configuration cannot be selected from artificial fixtures.
The project still needs reviewed labels under the agreed quality protocol,
Eric's confidence/fallback calibration, and end-to-end adaptive audio tests.

All smoke artifacts must remain marked `synthetic: true`, `conclusive: false`,
`deployment_ready: false`, and `selected_model: null`. They must never be handed
off as a trained speech-quality predictor. No `policy.json` is invented.

## Run the complete pipeline with synthetic fixtures

From `nfe-predictor-training/`, in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m experiments.train_predictor --synthetic-smoke --output artifacts/smoke-v1 --features "text5,rich,text5+rich,pca4(text5+rich)" --seeds 42,43,44 --epochs 20
```

On macOS, use `./.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.
Each output directory must be new. The command trains four feature variants
with three seeds, saves all twelve checkpoints and checks numerical export
round trips. These runs are useful for checking the software, not ranking
feature quality. The fixture labels are an artificial rule unrelated to audio.

## Run with reviewed data

The quality team must provide a versioned `patch-nfe-v2` JSONL and confirm its
exact `label_protocol`. `quality_pass` must represent observed, reviewed
pass/fail evidence, with null for unknown outcomes. The CLI checks that the
protocol is the one explicitly supplied by the caller and refuses names marked
unapproved, pending, provisional, synthetic or legacy. The flag is a caller's
attestation of approval; software cannot verify the team's actual review.

```powershell
.\.venv\Scripts\python.exe -m experiments.train_predictor --observations C:\data\reviewed_patch_observations.jsonl --approved-protocol TEAM_APPROVED_PROTOCOL_VERSION --output artifacts/reviewed-run-v1 --features "text5,rich,text5+rich,pca4(text5+rich)" --seeds 42,43,44 --epochs 20
```

Replace the path and protocol with the reviewed inputs. Do not pass the old
full-utterance sweep, unapproved pilot labels, or a planning example. Existing
schema/provenance validation still runs before training. Actual patch audio
collection requires a separate dots.tts environment: NVIDIA CUDA,
[Windows AMD ROCm](../ROCM_COLLECTION.md), or the
[explicit float32 CPU collector](../CPU_COLLECTION.md).

Optional static embeddings reuse the NumPy-only implementation in
`features/embeddings.py`. Supply a local model2vec-format directory through
`--static-embeddings NAME=DIR` and add specs such as
`text5+pca4(NAME)` or `pca8(NAME.raw)`. The frozen tokenizer, normalization,
embedding table and fitted PCA are exported with the model, including folded
PCA tables. No weights are downloaded automatically. The optional real-tokenizer
parity test requires the external model and `tokenizers`; an artificial embedding
table round-trip test runs in the default CPU environment.

## Experimental controls and selection

- Split seed 42 groups by prompt family before any fitting. Every patch,
  speaker, seed and NFE from one family stays in one split. Train-only feature
  fitting and scaling are reused unchanged for validation, test and inference.
- The existing 20-epoch Adam defaults are recorded in the report and each
  checkpoint; each candidate records its seed and best validation epoch.
- All nine model heads are retained. Only budgets with labels in **both training
  and validation** can be selected. Initial pilot coverage is 4/8/16/32; other
  heads are not trusted merely because their sigmoid produces a number.
- Diagnostic thresholds come from validation only. A candidate must match the
  fixed budget's observed validation pass rate and have complete paired
  validation coverage. Unknown outcomes cannot improve its rank.
- The feature choice minimizes mean validation NFE across all supplied seeds,
  then validation Brier, then CPU overhead. A representative seed is chosen by
  validation Brier. All choices are frozen before test scoring; test metrics
  must not be used to tune the features or threshold afterward.
- `--fixed-nfe` and `--fallback-nfe` default to 32 as provisional experiment
  settings. They require train/validation label support and are not quality
  guarantees. A real run's `selected_model` is a review candidate, never an
  automatically approved serving model. `deployment_ready` remains false.

The existing `experiments.feature_ablation` command additionally compares
switch-aware schedule cost estimates. Its legacy dry-run path is not used by
this pipeline. Mean NFE and estimated switch costs must not be described as
measured GPU speedup. Adaptive trajectories still need held-out audio and
end-to-end GPU measurements.

## Saved outputs and failure analysis

The run root contains `report.json`, `REPORT.md`, grouped split assignments,
code-file hashes, the source revision, exact package versions and configuration.
Synthetic runs also save their explicitly marked fixture rows for reproduction.
Every feature/seed subdirectory contains:

| File | Purpose |
| --- | --- |
| `checkpoint.pt` | Best-validation PyTorch state and experiment metadata |
| `model.npz` | Three W[in,out]/bias layers; ReLU between layers, sigmoid output |
| `preprocessing.json` | Exact ordered features, train-only means/stds and fit IDs |
| `feature_state.json`, `feature_arrays.npz` | Frozen text extractor, PCA and optional embedding state |
| `predictions.csv` | Validation/test probabilities, patch/family IDs, budget, observed mask and label |
| `selection_audit.csv` | Selected/fixed measured outcomes, chosen budget and fallback for every test patch |
| `failure_cases.csv` | Failed or unknown selected outcomes, without converting unknowns into failures |
| `evaluation.json` | Per-budget metrics, failure strata and CPU timing results |
| `sha256.json` | Digests of that candidate's artifacts |

The report separates new failures relative to fixed NFE, total paired failures,
unknown outcomes, paired coverage and fallback frequency. Failure analysis
groups results by family, chosen NFE and word-count bucket. These are descriptive
held-out diagnostics; sparse or missing labels do not establish reliability.

Timing reports measure warmed CPU batch-one feature extraction, Torch forward,
NumPy forward, cached-text normalization/forward, and uncached
features/normalization/forward, each at median and p95. The last includes
preprocessing but excludes policy selection and audio generation. They describe
the recorded Windows machine and prompt sample, not all hardware or workloads.

## Tony's numerical handoff

The `text5` candidate uses the existing canonical exporter unchanged. Its
`text5-plus-patch-index-v1` feature order and NPZ weights match the current
`nfe-predictor-inference` adapter. A matching `policy.json` must come from Eric's
approved calibration before serving; unsupported heads must remain excluded.

For richer variants, load the frozen feature recipe with the same NumPy-only
code used by the export round-trip check:

```python
import json
from pathlib import Path
from experiments.feature_bundle import load_features, vector

bundle = Path("artifacts/reviewed-run-v1/variant-1-seed-42")
pre = json.loads((bundle / "preprocessing.json").read_text(encoding="utf-8"))
extractor = load_features(bundle)
x = vector(extractor, "Hello, world!", patch_index=0, mean=pre["mean"], std=pre["std"])
# Feed x into Tony's NumPy MLP, using model.npz from the same directory.
```

This path needs NumPy and the shared feature modules, not Torch. Rich/PCA/
embedding recipes use `frozen-text-ablation-plus-patch-index-v1`; Tony must
register that extractor and its context requirements before loading those
bundles. Do not rename it to the six-input schema or fill a missing patch index
with zero. Coordinate per-patch worker/executor integration and switching
semantics separately. A saved numerical artifact is not a deployed predictor.

No models, labels, audio, or per-run synthetic comparison results are committed
to Git. Keep them in the ignored `artifacts/` directory and share the selected
reviewed run only after the team has approved the evidence and calibration.
