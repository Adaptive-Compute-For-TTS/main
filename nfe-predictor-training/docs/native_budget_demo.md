# Four-way audio comparison

Compare **fixed32, learned patch-adaptive, native default10 and explicit fixed4**
on the same pinned SOAR checkpoint, prompt and seed. Extract the entire demo
ZIP and open `START_HERE.html`; no Python is needed for playback. Listen to the
complete clips for artifacts, unnatural intonation, meaning changes and endings.
Natural intonation variation alone is acceptable under the proposed protocol.

The [initial two-case demo](../model_artifacts/v3_patch_state_ensemble/WATai_Native_Default_Comparison_2026-11-30.zip)
has eight players. Its [CSV](results/native_budget_comparison_2026_11_30/native_comparison.csv)
and [PDF](results/native_budget_comparison_2026_11_30/NATIVE_COMPARISON.pdf)
include physical evaluation counts and automatic diagnostics. The price case
favors default10 on compute and automatic naturalness; the longer sentence
favors adaptive on those diagnostics. Neither has a human quality verdict.

## What the controls mean

For **dots-studio/dots.tts-soar@2f9b3e18d70d670d4c701da2dc55ded5755815ce**
with **dots.tts@3cb6f94a571097b500038f1619959075282c5c98**, omitted sampling
options resolve to Euler10, guidance1.2 and speaker1.5. This is specific to
these pins. The [official card](https://huggingface.co/dots-studio/dots.tts-soar)
also describes a **separate distilled four-NFE checkpoint**, which is not
tested here. Fixed4 below means four evaluations on our same SOAR model.

New native controls use the original upstream Euler solver. The scheduler
returns its configured budget unchanged, and a wrapper counts actual velocity
evaluations. Each patch must have exactly 10 or 4 calls respectively. Default10
omits sampling overrides. All runs use float16, eager execution, one CPU thread,
the same checkpoint, seed and text-only conditioning. Existing fixed32 and
adaptive clips are authenticated by waveform hash before being reused.

The learned model and .95 cutoff stay frozen. Its reviewed heads cover only
4/8/16/32; there is no trained NFE10 head. The demo reports actual whole-clip
evaluation totals, since budget changes can also change patch counts. It makes
no relative wall-time or repeated-waveform claim for the native comparisons.

## Reproduce generation and publication

Use the separate GPU collection environment, not the CPU training environment.
First produce completed fixed32/adaptive benchmark directories using the
[state-model pipeline](patch_state_model.md). Each must contain a complete
`report.json` and its original audio paths. Then run from `nfe-predictor-training`:

```powershell
python -m scripts.benchmark_native_budgets --comparisons artifacts/ensemble-live-rollouts-v1 artifacts/ensemble-frozen-holdout-v1 --output artifacts/native-budget-additional-eight-v1
```

To combine disjoint completed native runs without regenerating them:

```powershell
python -m scripts.merge_native_comparisons --runs artifacts/native-budget-comparison-v1 artifacts/native-budget-additional-eight-v1 --output artifacts/native-budget-expanded-ten-v1
```

The merger rejects incomplete runs, mismatched runtime/checkpoint identities,
duplicate cases/policies, missing controls, altered audio and invalid physical
counts. Original run identities and report hashes remain in the merged evidence.
It does not create listening labels. Never overwrite a previous output directory.

Score the resulting run using the separate ASR and audio-quality environments:

```powershell
python -m quality_audit.score_benchmark --benchmark artifacts/native-budget-expanded-ten-v1 --output artifacts/native-budget-expanded-ten-v1-asr --backend asr
python -m quality_audit.score_benchmark --benchmark artifacts/native-budget-expanded-ten-v1 --output artifacts/native-budget-expanded-ten-v1-acoustic --backend acoustic --nisqa-source /path/to/NISQA
python -m quality_audit.render_native_comparison --run artifacts/native-budget-expanded-ten-v1 --output /path/to/a/new/demo-folder
```

See [audio-quality diagnostics](audio_quality_analysis.md) for optional scoring dependencies.
ASR WER and NISQA-TTS naturalness are diagnostics, not Pass/Fail labels. All new
full-policy outcomes remain unreviewed until someone actually listens under an
agreed protocol. This selected demonstration set is not population validation.

Windows CPU validation for the expanded-demo tooling: **293 passed, zero failed,
six optional skips** (`python -m pytest tests -q`). This does not claim a new Mac
test run; Shivani previously reported 194 passing tests on the shared branch.

## Expanded ten-example demo

[Download all 40 clips](../model_artifacts/v3_patch_state_ensemble/WATai_Four_Way_Expanded_Demo_2026-11-30_v2.zip), extract the whole ZIP and open `START_HERE.html`.
The page has prompt navigation, four players per example, actual patch schedules and transcripts. Playing a new clip pauses the previous one.

[PDF](results/native_budget_presentation_2026_11_30_v2/NATIVE_COMPARISON.pdf) Â· [CSV](results/native_budget_presentation_2026_11_30_v2/native_comparison.csv) Â· [verified evidence](results/native_budget_presentation_2026_11_30_v2/manifest.json).

The expanded four-way demo contains **10 matched prompts and 40 playable clips**, including six frozen unseen prompts. Total physical evaluations are fixed32 **6,496**, adaptive **4,256**, native default10 **2,000** and explicit fixed4 **836**. These are compute measurements. Assess pronunciation, natural intonation, speaker continuity and audible artifacts alongside the counts. All full-policy listening verdicts remain unknown; compute counts and automatic scores alone do not establish an overall quality ranking.
