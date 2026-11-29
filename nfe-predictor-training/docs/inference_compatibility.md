# Patch baseline and request-level inference

Reviewed `origin/nfe-predictor-inference` at commit
`876d3d66eb47570f996d36d54e7d121973d39dc6` on 2026-11-29 using Git, without
modifying that branch. Tony's current `nfe-adapter/predictor` supports an explicit
`audio_patch` prediction unit and canonical text5-plus-patch-index inputs.
The GPU worker still refuses patch-level bundles; per-patch serving is a
separate integration task.

| Contract | Training baseline | Current inference package |
| --- | --- | --- |
| Prediction unit | One controlled audio patch | `audio_patch` supported in predictor; live worker still uses request-wide choices |
| Inputs | Shivani's canonical five text features, then `patch_index` | Registered `text5-plus-patch-index-v1`; old request placeholder also retained |
| Outputs | Independent pass probabilities for each experimental budget | Independent probabilities and a calibrated policy selecting among supported heads |
| Normalization | Train-only mean/std on the six canonical patch inputs | Mean/std from `preprocessing.json`, validated against its registered extractor |
| Hidden states | Absent | Absent; additional context keys currently ignored |

The canonical six-input feature meanings and ordering now match. Patch-level
`predict_budget(context)` requires explicit `text` and `patch_index`; missing or
invalid patch indices use a safe fallback. This must not be confused with the
older six-input `basic_text_v0` request schema.

The export preserves the practical parts of Tony's proposed layout:

- `model.npz`: `W0,b0,W1,b1,W2,b2`, with each W shaped `[input, output]`;
  ReLU between layers and independent sigmoid after the last layer. Training
  dropout is absent at evaluation/export time.
- `metadata.json`: schema version 1, `model_type: mlp_npz`, explicit model version,
  prediction unit `audio_patch`, budget ordering and label protocol provenance.
- `preprocessing.json`: feature names in canonical order, train-only mean/std and
  extractor/schema name `text5-plus-patch-index-v1`.

Tony's current package registers the canonical patch extractor.
`deployment_ready` remains false and no `policy.json` is generated because
calibrated thresholds and the fallback are unresolved. The export is a numerical
handoff; his full bundle loader still requires an agreed policy. Unit tests
verify NPZ/PyTorch numerical equivalence; they do not claim live patch-level
inference works. Synthetic smoke weights must not be served.

The [experiment handoff guide](training_experiments.md) describes frozen feature
recipes for rich/PCA/static-embedding variants. Those use a separate versioned
schema and require a NumPy-only feature adapter registration in Tony's package;
they cannot be passed off as the canonical six inputs.

Coordinate with Tony and Yulchan on when the executor can call the predictor
per patch. Include `patch_index` explicitly and version the feature contract. A future
`llm_hidden` feature needs agreed dimensions, availability and inference cost,
a separate schema/model and matching preprocessing. Nothing in the current
baseline silently appends it or changes the serving package.
