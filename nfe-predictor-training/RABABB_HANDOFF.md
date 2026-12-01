# Rababb: predictor, features and audio-quality handoff

The latest research candidate is the [patch-state ensemble](model_artifacts/v3_patch_state_ensemble/README.md).
It uses causal LLM hidden state, text and patch index, with three independent
MLPs and shared training/inference preprocessing. The [model/experiment guide](docs/patch_state_model.md)
contains CPU reproduction, development results, overhead and Tony's live adapter.

The [compact audio demo](model_artifacts/v3_patch_state_ensemble/WATai_Patch_Adaptive_Live_Demo_2026-11-30.zip)
and [scientific PDF](docs/results/patch_state_demo_2026_11_30/DEMO_REPORT.pdf)
show real per-patch switching. The completed dollar-amount case executes
32/16/8 with six switches and 42.05% fewer NFEs; its two adaptive repeats match
exactly. Its median wall time is 2.37% slower over two variable samples and its
listening quality is unreviewed. The full CPU suite passes 279 tests, with six
optional skips; three optional quality integrations pass separately.

The expanded snapshot contains ten matched case/seed pairs and 17 actual
within-utterance switches. It uses 4,256 versus 6,496 NFEs against fixed32
(34.48% fewer). Six cases stay at32, one stays at8, and three vary budgets.
New full-policy listening labels remain absent. The native-default10/fixed4
comparison is separate; these32-relative savings do not establish an advantage
over stock sampling. That snapshot's CPU suite passes281 tests, with six
optional skips. See the current verification and release JSON for exact scope.


[Expanded four-way demo](model_artifacts/v3_patch_state_ensemble/WATai_Four_Way_Expanded_Demo_2026-11-30_v3.zip) and [exact results](docs/results/native_budget_presentation_2026_11_30_v3/native_comparison.csv).

The expanded four-way demo contains **10 matched prompts and 40 playable clips**, including six frozen unseen prompts. Total physical evaluations are fixed32 **6,496**, adaptive **4,256**, native default10 **2,000** and explicit fixed4 **836**. These are compute measurements. Assess pronunciation, natural intonation, speaker continuity and audible artifacts alongside the counts. All full-policy listening verdicts remain unknown; compute counts and automatic scores alone do not establish an overall quality ranking.

CPU validation: 293 passed, zero failed, six optional skips. The frozen model weights are unchanged.

The latest initial snapshot has **52 Pass, 18 Fail, 254 unknown**, across 19
reviewed contexts and five families. CSV-10 and Focused-2 protocol IDs remain
separate. [Protocol agreement and adjudication](docs/protocol_unification_proposal.md)
are pending; no initial research run creates team approval.

Shivani's setup/data branch is **`feature/nfe-predictor-training`**; Rababb's
model/experiment branch is **`rababb/feature/nfe-predictor-training`**. The
[audio-review package](docs/listening_review_handoff.md) contains both original
collection folders and current reviews. It is available locally to upload/share;
it has not been sent to anyone automatically.

| Deliverable | Current artifact |
| --- | --- |
| Reproducible training and saved model | [Three-seed model ZIP, weights, checkpoint, normalization/PCA and exact captured inputs](model_artifacts/v3_patch_state_ensemble/README.md); 18 fresh CPU fits reproduced all weights exactly. |
| Shared extractor and patch-level inference | `features/`, `training/state_dataset.py`, `training/state_predictor.py`; the explicit ten-input live adapter is `training/state_policy_generation.py`. |
| Feature/method experiments | 540 neural and 180 tree/forest fits compare text, pooled/PCA hidden and solver features. [Development results](docs/patch_state_model.md#development-results) distinguish probability quality from budget choice. |
| Quality failures versus compute | Development cutoff .95 selects 18 Pass, 0 Fail, 1 unknown, saving 1.24% actual total NFEs in isolated interventions. This is not a new full-policy speedup or final quality validation. |
| Failure and overhead analysis | All 18 actual failures retain human notes; waveform, pitch, spectrum, voicing and ending diagnostics do not create labels. Three-seed NumPy inference takes about .26 ms median locally, excluding GPU transfer/TTS. |
| Tony handoff | [Explicit state adapter and reproduction](docs/patch_state_model.md#live-integration-for-tony). The old six-input adapter cannot silently consume these weights. No automatic external message was sent. |

Older [CSV-10 results](docs/failure_search.md), [six-input selector report](docs/selector_deliverables.md)
and candidates below remain historical. New full-policy GPU recordings require
their own listening review; old single-patch labels cannot certify them.

## Original CSV-5 candidate and inference (historical)

The following describes the original model, not the corrected CSV-10 candidate
linked above. Its old zero-failure audit is superseded by corrected reviews.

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
