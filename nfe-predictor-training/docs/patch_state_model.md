# Patch-state model, experiments and demo

The latest [saved model](../model_artifacts/v3_patch_state_ensemble/README.md)
uses text, patch position and causal LLM hidden state to choose an NFE separately
for each audio patch. It is an experimental three-seed MLP ensemble. Final
quality approval, calibration and independent listening validation are pending.

## Open the demo

**Baseline scope:** fixed32 is the high-compute reference in this demo. The
pinned SOAR runtime's ordinary defaults are **Euler, 10 steps, guidance 1.2 and
speaker scale 1.5**; it does not contain our learned budget chooser. The
[official SOAR card](https://huggingface.co/dots-studio/dots.tts-soar) recommends
10–32 steps and lists a separate distilled four-NFE checkpoint. A reduction
against32 does not prove an advantage over default10 or fixed4. Those native
controls are reported separately; the distinct distilled checkpoint is
not part of this experiment. Do not describe the current result as faster than
default dots.tts. The completed [two-case four-way audio comparison](../model_artifacts/v3_patch_state_ensemble/WATai_Native_Default_Comparison_2026-11-30.zip)
and [exact results](results/native_budget_comparison_2026_11_30/native_comparison.csv)
now include native default10 and explicit fixed4. The price example costs
408 adaptive NFEs versus 220 at default10, with automatic naturalness
3.847 versus 4.015. The longer sentence costs 376 versus 390, with scores
4.097 versus 3.621. All eight clips have zero ASR WER; none has a human
full-policy verdict. These two selected cases do not establish a winner.

[Download the compact live demo](../model_artifacts/v3_patch_state_ensemble/WATai_Patch_Adaptive_Live_Demo_2026-11-30.zip),
extract it, and open `START_HERE.html`. No Python is required for playback.
The [scientific PDF](results/patch_state_demo_2026_11_30/DEMO_REPORT.pdf),
[feature comparisons](results/patch_state_demo_2026_11_30/feature_ablations.csv),
[actual GPU results](results/patch_state_demo_2026_11_30/actual_gpu_comparisons.csv)
and [verification](results/patch_state_demo_2026_11_30/verification.json) are
available separately.

In the completed dollar-amount case, the model executed 32/16/8 with six actual
within-utterance switches. It used 408 NFEs versus 704 for fixed32 (42.05% fewer).
Both timed adaptive repetitions reproduced the exact same waveform. ASR WER
was zero for both recordings; NISQA-TTS changed from 3.886 to 3.847. Human
full-policy listening verdicts are absent. Across two highly variable timing
samples, adaptive median wall time was 2.37% slower, so compute reduction must
not be presented as a measured speedup. Two short controls stayed at 32 and
matched their reference waveforms exactly.

The first published snapshot includes those three completed case/seed pairs.
The longer p004 comparison and six frozen new prompts are a separate extension;
pending or stopped attempts are not counted as completed tests. See
`live_demo_release.json` and the raw evidence for each published snapshot's scope.
The CPU suite passed 279 tests with six optional skips; three optional quality
integrations passed separately. The model remains an initial research candidate.

The expanded snapshot now includes **ten completed case/seed pairs**, with
17 actual within-utterance switches. Three cases vary budgets within the
utterance, one selects 8 throughout, and six stay at 32. Across these selected
cases the measured cost is **6,496 → 4,256 NFEs (34.48% fewer than fixed32)**.
This is not a saving relative to the default10 baseline. The p004 run uses
376 instead of 1,280 NFEs (70.63% fewer), with eight switches among 16/8/4.
The six new prompts have one audio pair each, and p004 uses its verified saved
reference; neither has repeated timing claims. All new policy listening
verdicts remain unknown. The updated CPU suite passes 281 tests, with six
optional skips, plus the three separately tested quality integrations.

## What changed

The original six-input baseline could not distinguish different acoustic states
at the same text/patch position. We captured the actual 1536-dimensional LLM
state immediately before each target patch and fitted four PCA components on
each training fold only. The resulting input has ten values: five text counts,
zero-based patch index and four projected hidden values.

The shared feature code is `features/` plus `training/state_dataset.py`.
`training/state_predictor.py` serves the same schema with NumPy only. The
canonical six-input MLP/training API remains available. This version reuses the
same MLP, seeded training, masked BCE, Adam and checkpoint/export utilities.

There are 324 controlled observations: 52 Pass, 18 Fail, 254 unknown. Only 70
known outcomes at 19 contexts across five families train the model. Each old
audio comparison changed one target patch with a fixed32 prefix/rest. Those
labels do not certify a new mixed-budget trajectory.

CSV-10 and Focused-2 retain their two initial protocol identifiers. Eight
focused outcomes conflict with the earlier ASR reference screen. The
[protocol proposal](protocol_unification_proposal.md) documents adjudication;
joint agreement is not inferred from a research training run. Unknown labels
remain masked. Neither whole-utterance benchmarks nor invented reviews enter
the targets.

## Development results

All five family folds are exploratory development: they have been inspected
repeatedly. PCA, normalization and model fitting see only the training families.
Seed 42/43/44 members are averaged rather than selecting the most favorable
seed. The .95 cutoff is preset and uncalibrated.

| Configuration | Mean development Brier | Failures missed at .5, of 18 |
| --- | ---: | --- |
| Text + patch, MLP, 20 epochs | 0.201706 | See raw per-seed comparison |
| Text + PCA4 hidden, MLP, 100 epochs | 0.193113 | 9 / 5 / 3 |
| Text + PCA4 hidden, mean of three MLPs | 0.175995 | 5 |
| Text + patch, shallow forest | 0.137434 | 7 / 9 / 9 |
| Text + initial noise/velocity, MLP, 20 epochs | 0.214570 | See raw per-seed comparison |

Lower Brier is better probability prediction, not automatically better budget
selection. The forest has better Brier; the MLP ensemble is selected as the
small causal-state demo candidate, not as a proven quality–speed winner.
Initial-noise/velocity features did not improve held-out prediction. Their first
denoiser evaluation is cached and reused, so the probe adds zero physical NFEs.

| Ensemble budget cutoff | Known Pass choices | Known Fail choices | Unknown choices | Mean target NFE | Isolated total NFEs saved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| .50 | 13 | 4 | 2 | 11.37 | 3.88% |
| .75 | 16 | 2 | 1 | 18.74 | 2.67% |
| .95 | 18 | 0 | 1 | 24.42 | 1.24% |

These total costs include all fixed32 patches around the one changed target.
They are not new full-policy speedups. At .95, target-budget reduction alone is
23.68%; that number must not be presented as a measured generation speedup.
The experimental ensemble exposes feature-range violations without a hard box
fallback. The old hard range veto rejected almost every unseen-family state.
Removing that veto enables extrapolation and adds uncertainty; .95 does not
mean a validated 95% probability of acceptable speech.

## Reproduce CPU training

Use Python 3.11 and [CPU_SETUP.md](../CPU_SETUP.md). Unzip the model package into
a separate folder. From the repository's `nfe-predictor-training/`, replace
`BUNDLE` below with the extracted bundle directory:

Use the environment's Python (`.venv\Scripts\python.exe` on Windows or
`.venv/bin/python` on macOS), shown as `python` below.

```bash
python -m pytest tests -q
python -m experiments.patch_state --observations BUNDLE/data/observations.training_v2.jsonl --capture BUNDLE/data/capture --output artifacts/reproduced-members --recipes text+hidden-pca4 --methods mlp --epochs 100 --seeds 42,43,44
python -m experiments.assemble_state_ensemble --study artifacts/reproduced-members --output artifacts/reproduced-ensemble
```

All 18 selected-recipe fits were rerun on Windows and recovered every saved
weight exactly. PyTorch reload and standalone NumPy parity were checked.
Cross-platform bits need not match. Shivani reported 194 shared-branch tests
passed on her Mac; this expanded research suite was tested on Windows only.
Optional tree comparisons use `requirements-state-research.txt`, separate from
the minimal CPU environment and from GPU/dots.tts dependencies.

## Live integration for Tony

```python
from training.state_predictor import StatePredictor
from training.state_policy_generation import generate_state_policy

predictor = StatePredictor("BUNDLE")
result = generate_state_policy(
    runtime, predictor, text="The kettle is already on the stove.",
    threshold=.95, ode_method="euler", guidance_scale=1.2, speaker_scale=1.5,
    prompt_audio_path=None, prompt_text=None,
)
print(result["nfe_per_patch"])
```

`runtime` belongs to the separate functioning GPU environment. Use the pinned
`dots-studio/dots.tts-soar@2f9b3e18d70d670d4c701da2dc55ded5755815ce`,
float16 and eager generation. The adapter checks teacher/precision, obtains
each current hidden through the scheduler, resets history per utterance and
checks that chosen budgets equal the existing executor's actual calls.
Never feed generated target audio into this pre-generation predictor.

The working installation uses dots.tts source commit
`3cb6f94a571097b500038f1619959075282c5c98` plus the repository's
[`dots_tts_scheduler_hook.patch`](../../gpu-executor/patches/dots_tts_scheduler_hook.patch),
and an editable install of `gpu-executor/`. Unmodified upstream source does
not expose these scheduler/executor hooks. The existing
[separate AMD environment instructions](../ROCM_COLLECTION.md) include the
source pin, patch and package installation. The hook supplies
`PatchInfo.llm_hidden` before the target patch's solver; the selected model
expects its last 1536-channel hidden vector. Frozen PCA/normalization produce
the ten inputs in `preprocessing.json` order. Apply ReLU per MLP, independent
sigmoid per budget, then average the three probability vectors. Do not average
the weights or apply softmax. The NPZ arrays have a leading member axis of 3.

Default standalone `recommend()` returns 32; live research generation explicitly
enables experimental selection. No hardcoded alternation creates the schedule.
The old six-input Tony adapter cannot silently load ten-input weights. No
message or file has been sent to Tony automatically.

## Failure analysis and timing

The reviewed pilot uses one no-reference-audio conditioning setup and five
prompt families. New reference voices, languages and voice-cloning conditions
are not validated by these labels. The research adapter's teacher/precision
checks do not establish quality for those unseen conditions.

The demo report audits all 18 human failures using paired waveforms, log-mel
spectra, voicing, pitch and ending energy, alongside the actual listening notes.
These are post-generation diagnostics; natural prosody differences can be
acceptable, and automatic scores cannot replace listening labels. In one
context the same LLM hidden input produces Pass and Fail across noise seeds,
which limits deterministic prediction from those inputs alone.

Three 1,000-call Windows CPU batches measured approximately 0.260–0.264 ms
median for text extraction, frozen PCA, normalization, three NumPy forwards and
budget choice. CPU hidden summarization adds approximately 0.106–0.109 ms.
GPU transfer and generation are excluded. Actual synchronized generation
timing, emitted NFE counts, switching and unreviewed new audio are reported
separately in the demo results; software timing is not a quality guarantee.

`scripts/benchmark_state_policy.py` uses a warmup and repeated alternating
order for training-prompt timing cases. With `--prompt-manifest`, it defaults
to one fixed/adaptive audio pair per new prompt: audio diagnostics, not a timing
benchmark or repeatability check. Add `--time-new-prompts` to request full
warmup/repeated timing there too. The run identity records the actual mode.

For the longer p004 demo, `scripts/compare_state_recorded_reference.py` generates
one adaptive recording against its authenticated existing fixed32 WAV. It checks
the waveform hash, actual all32 schedule, generation settings and exact captured
replay evidence. It does not import a listening verdict or claim new baseline
timing/repeatability. Repeated timing remains available for the shorter cases.

## Expanded native-budget comparison

[Playable ZIP](../model_artifacts/v3_patch_state_ensemble/WATai_Four_Way_Expanded_Demo_2026-11-30_v3.zip) Â· [PDF](results/native_budget_presentation_2026_11_30_v3/NATIVE_COMPARISON.pdf) Â· [CSV](results/native_budget_presentation_2026_11_30_v3/native_comparison.csv).

The expanded four-way demo contains **10 matched prompts and 40 playable clips**, including six frozen unseen prompts. Total physical evaluations are fixed32 **6,496**, adaptive **4,256**, native default10 **2,000** and explicit fixed4 **836**. These are compute measurements. Assess pronunciation, natural intonation, speaker continuity and audible artifacts alongside the counts. All full-policy listening verdicts remain unknown; compute counts and automatic scores alone do not establish an overall quality ranking.

The Windows CPU suite passes 293 tests with six optional skips. Model ZIP and weights remain unchanged. This expanded suite was not run on a Mac.
