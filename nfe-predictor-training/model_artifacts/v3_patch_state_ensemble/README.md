# Patch-state ensemble: saved research model

[Download the model ZIP](WATai_Patch_State_v1_Research_Candidate.zip).
Extract it, then open its README. The archive includes actual weights,
`checkpoint.pt`, frozen normalization/PCA, shared NumPy inference code,
a recorded example input, labels and compact replay-verified training states.
It requires NumPy 2.2.6 for inference; audio playback needs no Python.

[Download the live audio demo](WATai_Patch_Adaptive_Live_Demo_2026-11-30.zip),
extract the whole ZIP, then open `START_HERE.html`. The compact package includes
playable audio, actual per-patch budget decisions, the model ZIP and experiment
tables. The [full scientific report](../../docs/results/patch_state_demo_2026_11_30/DEMO_REPORT.pdf)
includes all 18 reviewed-failure waveform/pitch analyses.

The demo compares against fixed32 as a high-compute reference. Our pinned SOAR
runtime defaults to fixed10, and a separate distilled four-NFE checkpoint also
exists. The current32-relative savings do not establish that this predictor
beats either native default10 or fixed4. Native controls are evaluated
separately; see the [baseline scope](../../docs/patch_state_model.md#open-the-demo).

The [completed four-way comparison](WATai_Native_Default_Comparison_2026-11-30.zip)
adds native default10 and explicit fixed4 to two cases. Extract it and open
`START_HERE.html` for all eight players. The [exact results](../../docs/results/native_budget_comparison_2026_11_30/native_comparison.csv)
include physical NFEs and automatic audio diagnostics; human verdicts are absent.


[Download the expanded four-way demo](WATai_Four_Way_Expanded_Demo_2026-11-30_v2.zip) and open `START_HERE.html`.

The expanded four-way demo contains **10 matched prompts and 40 playable clips**, including six frozen unseen prompts. Total physical evaluations are fixed32 **6,496**, adaptive **4,256**, native default10 **2,000** and explicit fixed4 **836**. These are compute measurements. Assess pronunciation, natural intonation, speaker continuity and audible artifacts alongside the counts. All full-policy listening verdicts remain unknown; compute counts and automatic scores alone do not establish an overall quality ranking.

```bash
python predict.py --input example_input.json --experimental --threshold .95
```

This scores a recorded pre-patch example, not new audio. Without
`--experimental`, selection returns reference NFE 32.

The model averages pass probabilities from three independently trained
10 → 64 → 32 → 9 MLPs (seeds 42, 43, 44; 9,243 total parameters).
Inputs are five text counts, patch index and four PCA components of the current
1536-dimensional causal LLM hidden state. Each patch receives its own choice.
The smallest supported budget reaching the preset .95 cutoff is used; otherwise
selection falls back to 32. Only 4/8/16/32 have reviewed labels. Other heads are
hidden and cannot be selected. The experimental policy exposes feature-range
violations without a hard range veto. This permits uncertain extrapolation.

The saved preprocessing must accompany the weights. Tony's older six-input
adapter cannot load this ten-input schema without the explicit state adapter.
See [integration and reproduction](../../docs/patch_state_model.md).

Training uses the existing masked BCE/Adam implementation, 100 preset epochs,
lowest training-loss checkpoint, and train-only normalization/PCA. The combined
initial data has 70 known labels, 19 contexts and five families. Both original
protocol identifiers remain preserved; final joint quality approval is absent.

The five-family development ensemble Brier is 0.175995; at score cutoff .5 it
misses 5 of 18 failures. With budget cutoff .95, selected outcomes are 18 known
Pass, zero known Fail and one unknown. Total emitted NFEs for those isolated
one-patch interventions fall by 1.235955%. These inspected development folds
do not establish a quality-safe final model or a full-policy speedup. Forest
baselines have better development Brier; the ensemble is a causal-state demo
candidate, not a proven best configuration. Actual full-policy evaluation is
reported separately.

Provenance:

- Original member training source: `a500002da2399c3b5049a73ed93b65c80737b545`.
- Ensemble/export source: `3347889639bfcc549936b2e45264a6dbe03f42c1`.
- Dataset SHA-256: `861a96543b208e23b29b27c736c6e9fbfd295cc7b4ba4069951dc6e508e22dab`.
- Model NPZ SHA-256: `9c40f2e57c2e3cf7beecfab1fdc2deae6fa74bf56ca82d8c033c085aae50a9db`.
- ZIP SHA-256: `d8545a8a1a09bf6a3a5db0009580d91efc10b078c936cd07ee6bd54fa8cc6164`.

The archive is immutable. `release_report.json` records reload/integrity checks.
The expanded model was tested on Windows. Shivani reported 194 tests passed on
her Mac for the shared CPU branch; this expanded suite has not been run there
by this agent. Cross-platform model bits may differ.
