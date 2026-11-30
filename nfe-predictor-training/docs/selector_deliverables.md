# Patch-level predictor: model, experiments and measured tradeoffs

Historical six-input model report. See the newer [patch-state model](patch_state_model.md) for causal hidden features, the combined initial reviews and current candidate.

The trained model, frozen preprocessing, shared extractor, feature experiments,
failure analysis and experimental patch executor are implemented. **The current
labels do not establish a quality-safe final model.** This report adds an actual
full-policy GPU benchmark to the earlier isolated target-patch experiments.

[Printable report](results/selector_deliverables_2026_11_30/DELIVERABLES.pdf),
[GPU comparison CSV](results/selector_deliverables_2026_11_30/gpu_comparison.csv),
[policy comparison CSV](results/selector_deliverables_2026_11_30/policy_comparison.csv)
and [all policy decisions](results/selector_deliverables_2026_11_30/all_policy_decisions.jsonl)
contain the deliverables. The local portable review folder also includes an HTML
report with playable recordings. Audio files and the large teacher model are
kept outside Git; the PDF/figures and measurements are committed here.

## What is predicted for each patch

The target is a separate probability of meeting the listening quality criteria
at each NFE budget. The six inputs are character count, word count, punctuation
count, digit count, average word length and the zero-based patch index. The
6 → 64 → 32 → 9 MLP has 2,825 parameters. It uses prompt text and patch position;
it does not observe hidden TTS states, latent difficulty or previously generated
audio. The same `features/` implementation serves training and frozen inference.

Unknown outcomes are masked out of BCE. Normalization is fitted on training
examples only. The frozen candidate uses Adam at 0.001, seed 42 and 100 epochs.
Only NFE 4/8/16/32 have training labels; other heads are returned as null and
cannot be selected. The default policy returns 32. Experimental selection picks
the smallest supported budget whose uncalibrated score reaches 0.95, falling
back to 32 outside training feature ranges. That cutoff and range guard have
not been validated as quality guarantees.

Use the [versioned model package](../model_artifacts/v1_1_candidate/README.md)
for `model.npz`, `checkpoint.pt`, preprocessing, extractor and standalone
inference. The [training build command](../model_artifacts/v1_candidate/README.md#reproduce-the-frozen-candidate)
reuses the existing trainer; no second training framework was introduced.
Tony's pinned numerical adapter matched all 72 checked cases. The experimental
benchmark uses WatAI's existing scheduler and Euler executor; production worker
integration and rollout checks are still separate work. No message was sent to
Tony automatically.

## Training labels and the missing decision examples

The dataset has 288 isolated target-patch observations across 72 comparison
contexts, but only 29 known human outcomes: **27 Pass, 2 Fail, 259 unknown**.
The known outcomes cover nine contexts and two prompt families. The exact
initial-testing protocol is `rababb-human-listening-initial-test-v1`; final
quality-team approval is not recorded.

Every one of those nine contexts has an observed Pass at NFE 4. There is **no
reviewed context where 4 fails while a higher budget passes**. Both failures
are at 8/16 in one shared context. This data supports testing the pipeline, but
does not yet teach the selector when spending more compute is necessary.
Always-4 is therefore an essential baseline.

All six available exploratory family-holdout selectors (two families × three
seeds) fall back to 32 throughout their held-out families, saving zero NFE.
These folds were already used for development; they are not an untouched final
test. The frozen 100-epoch model ties the always-Pass Brier baseline at 0.068966
and still misses both failures at a 0.5 probability cutoff in those folds.

## Original single-target-patch audit

Each original run changes one patch while the other patches use NFE 32. Counts
include actual emitted patches, whose number can change with the intervention.
They are not end-to-end timing measurements. The known outcomes below overlap
training; unknowns are never counted as Pass.

| Policy | Emitted NFE saved | Human Pass | Human Fail | Unknown |
| --- | ---: | ---: | ---: | ---: |
| Fixed 32 / default | 0% | 7 | 0 | 65 |
| Fixed 4 | 3.421% | 9 | 0 | 63 |
| Fixed 8 | 3.568% | 6 | 1 | 65 |
| Fixed 16 | 2.590% | 5 | 1 | 66 |
| Experimental model, cutoff 0.95 | 0.709% | 9 | 0 | 63 |

The experimental model chooses 4 in 12 contexts and 32 in 60. Nine reviewed
outcomes out of 72 gives only 12.5% outcome coverage. With 63 unknowns, its
possible cohort failure fraction spans 0–87.5%; this is a logical bound, not a
statistical confidence interval. The audit also reports six threshold settings
without choosing a new threshold from their results.

## Actual full-policy GPU generation

This test applies the selected NFE **before every generated patch**. It does
not apply the old isolated-patch listening labels to a different full trajectory.

Hardware/runtime: AMD Radeon RX 6650 XT, Windows, Python 3.11.0,
Torch 2.11.0+rocm10.0.0 / HIP 7.15.26333, float16, eager execution.
Teacher: `dots-studio/dots.tts-soar@2f9b3e18d70d670d4c701da2dc55ded5755815ce`.
The existing model/cache and driver were reused. No CUDA requirement was added
to CPU training, and no paid service was used.

The GPU runtime emitted missing-Triton and MIOpen grouped-convolution fallback
warnings. Windows PowerShell reported the redirected native stderr as an error
status, although the benchmark wrote its completion marker and all 27 outputs
passed the artifact checks. A separate zero-exit stderr fixture reproduced
PowerShell's false success flag. The original process's native exit code was
not separately captured; the output checks, completed scoring and exact hashes
are the evidence for this run. These runtime warnings do not affect the CPU
training environment.

For each of three prompt/seed pairs, each of three policies had one excluded
warmup and two timed repeats, with alternating order. Times synchronize the GPU
around `generate`; loading, warmup, scoring and WAV writing are excluded.
Same-seed repeats reproduced exact waveform hashes. No run reached the 100-patch
cap. There were 27 generated runs total, 18 timed runs and six unique waveforms.

| Case | Fixed 32 median | Adaptive median | Time saved | Adaptive NFE | TTS naturalness Δ |
| --- | ---: | ---: | ---: | --- | ---: |
| Kettle, seed 42 | 86.45 s | 25.99 s | 69.94% | 4 throughout | −0.948 |
| Kettle, seed 43 | 64.95 s | 10.89 s | 83.23% | 4 throughout | −0.112 |
| Unseen “Wow…”, seed 42 | 43.37 s | 42.91 s | No NFE reduction | 32 throughout | 0.000 |

The kettle prompt overlaps training. Its adaptive waveform is **exactly the
always-4 waveform**, so this demonstrates the speed of using 4, not a learned
advantage over always-4. Seed 42 produces 17 versus 16 patches (2.72 versus
2.56 seconds of audio); seed 43 produces 15 in both cases. Both patch count
and per-patch effort affect cost.

For the unseen prompt, the adaptive waveform is exactly the fixed-32 reference.
The approximately 1% observed timing difference has zero NFE reduction and is
not evidence of a useful speed improvement. Always-4 takes 8.01 seconds there,
but its perceptual quality is also unreviewed. These three cases with two timed
repeats are not a general hardware benchmark; comparisons are within each case.

All nine case/policy outputs pass the signal screen and have WER/CER zero.
However, NISQA-TTS naturalness drops markedly for the seed-42 adaptive kettle
audio. **None of the new full utterances has a human quality verdict.** The
automatic score does not establish a failure label or quality preservation.
No speaker-similarity model was run in this ASR environment.

## Waveforms, intonation and failure analysis

The report includes shared-scale waveforms, log-mel spectra, pitch diagnostics
and shaded ending regions for every new case. Aligned full/ending spectral,
voicing and pitch differences are exported in the acoustic JSON. Confident pYIN
pitch frames are sparse, so these recordings do not support a reliable pitch
or intonation conclusion from that estimator alone. A visible spectral change
can reflect acceptable prosody; it cannot directly assign a Pass/Fail label.

The [earlier analysis of all 240 pilot WAVs](audio_quality_analysis.md) covers
the original heard failures: WER missed both “Weird sound” and “Bad ending”.
TTS naturalness and auxiliary quality each miss one of them; post-hoc spectral
ranking also has false alarms among reviewed Pass samples. No automatic score
is substituted for human quality labels. These audio diagnostics are available
only after generation and are not predictor inputs.

## Feature ablations and overhead

The [six-recipe study](partial_review_experiments.md) trained 42 initial models
with basic/richer counts, their concatenation, pinned static Potion embeddings
and PCA variants. Four recipes support exploratory family holdouts:

| Recipe | Mean Brier, 20 epochs | Seed SD | Feature + normalization + NumPy forward median |
| --- | ---: | ---: | ---: |
| Basic text5 + patch index | 0.070574 | 0.005934 | 0.04175 ms |
| Rich counts | 0.223328 | 0.012520 | 0.06440 ms |
| Basic + rich | 0.099206 | 0.026155 | 0.08215 ms |
| Potion embeddings | 0.230295 | 0.016453 | 0.15200 ms |

PCA holdouts are unavailable because a training fold has only one unique text
and zero PCA variance. They are not reported as zero error. Basic features were
retained for simplicity and numerical compatibility. They have not established
a reliable quality–speed advantage. The current 100-epoch standalone model
separately measured 0.051–0.056 ms warm scoring median; cached text plus Tony's
normalization/forward pass measured 0.0127 ms. These local CPU microbenchmarks
exclude startup/model loading and do not imply cross-machine timings.

## Verification and reproduction

Windows CPU tests: **225 passed, 0 failed, 5 optional tests skipped**. The suite
includes synthetic CPU training/export fixtures and the per-patch executor
contract. A separate 1,000-case synthetic text/patch stress test found finite,
repeat-exact probabilities, supported budgets and enforced fallback throughout;
4,200 random score/cutoff decisions checked budget-order sensitivity. Synthetic
software checks do not create quality labels. `pip check` passes in the pinned
CPU environment. Mac wheel compatibility was reviewed; **no Mac tests were run**.

Follow [CPU_SETUP.md](../CPU_SETUP.md), then run from `nfe-predictor-training/`:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m experiments.selector_deliverables --bundle PATH_TO_EXTRACTED_V1_1_BUNDLE --observations datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl --cost-records docs/results/partial_review_csv5_automatic_audit.jsonl --acoustic-records docs/results/paired_audio_quality_csv5_diagnostics.jsonl --output artifacts/selector-audit-new
.\.venv\Scripts\python.exe scripts/stress_selector.py --bundle PATH_TO_EXTRACTED_V1_1_BUNDLE --output artifacts/stress-new.json
```

To reproduce the six development-fold policy evaluations, add
`--development-root artifacts/CANDIDATE_BUILD/development-epochs-100` after
rebuilding the candidate. GPU collection remains separate from CPU training.
The GPU script uses the existing local pinned collection runtime/cache described
in the pilot collection documentation; it is not a standalone CPU install:

```powershell
..\.local\amd-probe\.venv\Scripts\python.exe scripts/benchmark_selector_audio.py --bundle PATH_TO_EXTRACTED_V1_1_BUNDLE --output artifacts/gpu-benchmark-new --repeats 2 --max-patches 100
```

Use the separate ASR and [optional quality environments](audio_quality_analysis.md#reproduce-in-a-separate-cpu-quality-environment)
to run `python -m quality_audit.score_benchmark --benchmark artifacts/gpu-benchmark-new --output NEW_SCORE_DIRECTORY --backend asr`
or `--backend acoustic --nisqa-source PATH_TO_PINNED_NISQA`. Neither backend
creates listening labels. NISQA weights remain external and retain their
upstream noncommercial research license.

`python -m quality_audit.render_deliverables --run RUN_DIRECTORY --output NEW_REPORT_DIRECTORY`
builds the PDF, plots, CSV, HTML audio players and integrity manifest in the
quality environment. Run directories must be new; existing results are not
overwritten. Exact provenance and software-check results are in
[verification.json](results/selector_deliverables_2026_11_30/verification.json).
Scoped Git attributes preserve the hashed artifact bytes and recorded experiment
source line endings across Windows and macOS checkouts.

## Remaining scientific and integration work

The next useful data must include more independent reviewed families, multiple
failure contexts and examples that distinguish cheap from expensive budgets.
Record final protocol approval, keep a separate calibration split, freeze the
policy and evaluate on an untouched final set. Do not train on legacy
full-utterance benchmarks or replace unknowns with automatic labels. Production
patch-worker integration and rollout validation follow those gates. These are
real remaining requirements, not completed deliverables.
