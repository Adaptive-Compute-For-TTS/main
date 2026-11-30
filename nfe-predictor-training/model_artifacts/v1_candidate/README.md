# WatAI NFE predictor v1 candidate

The [v1.1 package](../v1_1_candidate/README.md) now adds actual NFE recommendations.
This original v1 package is retained unchanged as the trained-weight source.

This directory contains the trained, frozen model for Tony's numerical integration work. **It is not a validated final quality predictor.** The model was trained from actual reviewed labels; no unknown outcomes were filled automatically.

- [Download the complete model ZIP](WATai_NFE_Predictor_v1_Candidate.zip): weights, CPU checkpoint, frozen feature extractor, preprocessing, inference script, training data/evidence, requirements and integrity manifest.
- [Exact release report](release_report.json): model selection, data coverage, timing and failed quality gate.
- [Waveform and naturalness evaluation](../../docs/audio_quality_analysis.md): the heard failures and why WER alone misses them.

## Frozen configuration

Canonical text features plus zero-based patch index; 6 -> 64 -> 32 -> 9 independent logits, 2,825 parameters. NFE heads are 4/6/8/10/12/16/20/24/32. Only 4/8/16/32 have observed training outcomes.

The epoch budget is **100**, with fixed seed 42. We compared 20/100/300 epochs using the two available prompt-family development folds and seeds 42/43/44. Lowest mean development Brier selected 100; 300 tied, so the smaller budget won. Seed 42 was fixed before scoring, not selected as the best seed.

| Epoch budget | Mean development Brier | Seed standard deviation | Failures predicted Pass at 0.5, each seed |
| --- | --- | --- | --- |
| 20 | 0.070574 | 0.005934 | 2/2/2 |
| 100 | 0.068966 | 0.000000 | 2/2/2 |
| 300 | 0.068966 | 0.000000 | 2/2/2 |

The always-Pass baseline also scores 0.068966 on these 29 labels. The model therefore has not demonstrated useful held-out failure detection. These folds were used for candidate selection and are not an untouched final test. Training-only BCE at the frozen epoch was 0.149880; lower training loss does not establish deployment readiness.

## Use the saved model

Unzip the package. With Python 3.11, install `requirements-inference.txt` (NumPy 2.2.6 only), then run inside the extracted folder:

```bash
python predict.py --prompt "The kettle is already on the stove." --patch-index 0
```

`pass_probabilities` contains uncalibrated estimates. Untrained heads are null; `outside_training_feature_range` reports a simple range check. `recommended_nfe` remains null because no validated selection policy exists. Numerical integration can use `model.npz` and `preprocessing.json`; GPU inference and the live patch worker are separate.

## Reproduce the frozen candidate

On `rababb/feature/nfe-predictor-training`, follow [CPU_SETUP.md](../../CPU_SETUP.md). From `nfe-predictor-training/`:

```powershell
.\.venv\Scripts\python.exe -m experiments.build_candidate --observations datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl --output artifacts/candidate-new
```

On macOS, replace the interpreter with `./.venv/bin/python`. Every output directory must be new. The existing masked-loss trainer is reused; a second predictor training framework was not introduced. All pre-generation feature extraction comes from the same `features/` implementation copied into the bundle.

The source has **27 passes, two failures and 259 unknowns**, spanning two reviewed prompt families. Exact initial-testing protocol: `rababb-human-listening-initial-test-v1`. Quality-team approval is not recorded. The archive includes its exact source data and review evidence.

Windows CPU export passed 72 NumPy/Torch cases; same-machine retraining was bitwise identical. Numerical parity with Tony's pinned adapter was also checked (see the branch handoff). Mac wheel compatibility was reviewed; no Mac execution is claimed.

The [independent CPU benchmark and Tony parity evidence](standalone_benchmark_and_tony_parity.json)
records 72 exact matches. Three warm 1,000-call batches measured 0.051-0.056 ms
median standalone scoring and 0.0127 ms median with cached prompt features plus
normalization and Tony's forward pass. These are local microbenchmarks.

Archive SHA-256: `04b8f881908ea885f622c1b5357fcc6f96a00d22816922f062cee80bb9dcdd3b`. The ZIP also contains a per-file SHA256 manifest.

## Validation still required

Diverse independent reviewed prompt families, more failure contexts, recorded quality-protocol approval, final held-out evaluation and policy calibration are needed before production NFE selection. Both current failures share one prompt/patch context. Naturalness, waveform differences and intelligibility scores are diagnostic evidence, not replacement human labels.
