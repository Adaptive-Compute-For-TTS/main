# Rababb: predictor, features and audio-quality handoff

Shivani's shared dataset/setup branch is **`feature/nfe-predictor-training`**.
This model/research branch is **`rababb/feature/nfe-predictor-training`**.
The two branches share the same exact partial human-review dataset. Our new
model files and analysis do not need to be merged into her model branch.

## Deliverables

The [complete selector evaluation](docs/selector_deliverables.md) adds a printable
report, raw comparisons and an actual per-patch GPU benchmark. Two training-prompt
runs save about 70%/83% generation time but have lower automatic naturalness scores;
new full-utterance listening labels are absent. The model matches always-4 there.
An unseen-family control falls back to 32 with reference-identical audio.

| Requested deliverable | Artifact and verification |
| --- | --- |
| Reproducible training code | Existing MLP/trainer, masked loss, seeded loaders and train-only normalization; [candidate build command](model_artifacts/v1_candidate/README.md#reproduce-the-frozen-candidate). |
| Saved model and preprocessing | [v1.1 selector package](model_artifacts/v1_1_candidate/README.md): unchanged actual v1 weights/preprocessing plus a tested experimental NFE decision layer. |
| Quality failures versus compute | [Measured counts and paired audio analysis](docs/audio_quality_analysis.md#quality-failures-versus-compute), including unknown coverage and actual emitted NFE across complete utterances. |
| Model handoff for Tony | [Current model card](model_artifacts/v1_1_candidate/README.md) and [weight numerical parity/overhead report](model_artifacts/v1_candidate/standalone_benchmark_and_tony_parity.json). Weights are unchanged; 72 cases matched his pinned adapter exactly. |
| Shared training/inference extractor | The canonical `features/` source is copied into the standalone bundle and verified against the input schema. No generated-audio features enter this pre-generation model. |
| Feature ablations | [Six-recipe study](docs/partial_review_experiments.md): basic, richer counts, concatenation, PCA1 and pinned static text embeddings; 42 initial model fits. |
| Failure analysis | [Original waveform, log-mel, pitch, voicing and ending plots](docs/audio_quality_analysis.md), plus paired TTS naturalness and auxiliary distortion scores for all 288 observations. |
| Overhead and configuration choice | Canonical six-input model selected for numerical integration; [three-batch CPU benchmark](model_artifacts/v1_candidate/standalone_benchmark_and_tony_parity.json). No configuration has demonstrated reliable final quality detection. |

## Frozen candidate and inference

The model is 6 -> 64 -> 32 -> 9, with 2,825 parameters. Development comparisons
selected **100 epochs**, fixed seed **42**. Both 100 and 300 epochs tied at
0.068966 mean development Brier; fewer epochs broke the tie. The always-Pass
baseline also scores 0.068966 and both failures are still predicted Pass in the
development family holdouts. This is **a trained research candidate**, not a
validated final quality model.

Unzip the model package. With Python 3.11 and `requirements-inference.txt`
(NumPy 2.2.6 only), run:

```bash
python predict.py --prompt "Hello, how are you?" --patch-index 0
```

The output contains uncalibrated pass estimates for observed heads. Unsupported
heads are null. In v1.1, the default CLI and `recommend()` return reference NFE 32.
Add `--experimental` / `experimental=True` to choose the cheapest supported budget
above a preset threshold, with range/failure fallback to 32. The reviewed kettle
example returns NFE 4. [Policy outcomes and coverage](docs/nfe_selection_policy.md)
remain exploratory; deployment-ready is false. Tony can use the weights and frozen
preprocessing for numerical integration; live patch-worker integration remains
a separate step. No message or package has been sent to Tony automatically.

Warm standalone scoring took about 0.051-0.056 ms median over three 1,000-call
batches on this Windows CPU. With prompt text features cached, normalization
and Tony's forward pass took 0.0127 ms median. These are local microbenchmarks,
not generation speedups or cross-machine guarantees.

## What the audio analysis established

WER missed both reviewed failures. NISQA-TTS naturalness declined for the weird
sound, but improved slightly for the bad ending. Auxiliary distortion scores
showed the opposite pattern. Aligned spectral differences ranked the failures
better on this reviewed sample, but some human Pass recordings had larger
differences. A difference cannot be converted directly into a perceptual verdict.

All 240 original WAVs and all 288 pairs were processed; matching state/noise and
audio provenance are retained. No automatic score filled a human label. The
dataset still has **27 Pass, 2 Fail, 259 unknown** outcomes from two reviewed
families, under `rababb-human-listening-initial-test-v1`. The two failures share
one prompt/patch context. Final quality-team approval is not recorded.

## Validation required before final model selection

The engineering artifacts are reproducible and packaged. The current data does
not establish a quality-safe final configuration. Broader independent reviewed
families, failures in additional contexts, recorded quality criteria, an
untouched final evaluation and policy calibration remain necessary. Development
folds used to choose the model cannot also serve as its final test.

CPU training and inference are separate from GPU audio generation. The optional
offline quality environment also runs on CPU. Windows was executed; Mac wheel
compatibility was reviewed, not executed. Cross-platform bitwise equivalence
is not claimed. Original audio and pretrained external quality-model weights
are not included in this Git branch.

Current selector verification: **217 CPU tests passed, 0 failed, 5 optional skipped**;
see the [v1.1 verification record](model_artifacts/v1_1_candidate/verification.json). The separate
quality environment passed **7 integration tests**. Both environments passed
`pip check`. The three upstream audioread deprecation warnings concern Python
3.13 removals; this setup uses Python 3.11. See the
[exact verification record](docs/results/rababb_candidate_verification.json).
