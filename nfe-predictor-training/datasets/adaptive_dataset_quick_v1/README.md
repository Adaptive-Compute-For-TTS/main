# Adaptive dataset pilot v1

WATcloud job `784480` collected eight controlled candidates on a shared RTX 4090
using the [quick collection plan](../../configs/adaptive_dataset_quick_v1.json).
For prompt `p001` and seed 42, two explicit speaker references each have NFE 4,
8, 16, and 32 candidates for patch 0. All other patches used NFE 32. Each
candidate matched its reference's incoming state and noise. The fixed
reference waveform for each voice matched the canonical fixed executor.

All eight clips were readable and matched their audio hashes. Whisper
large-v3 found zero word and character errors across the eight clips. The
team's WavLM speaker similarity scores ranged from 0.8925 to 0.9299. The four
clips for speaker B had 0.80 to 1.02 seconds of leading silence, including the
NFE 32 reference. [Screening results](screening.csv) identify each clip by
comparison ID, NFE, and audio hash. These measurements are screening evidence.
Listening verdicts and approved pass/fail labels are pending.

## Inventory coverage

| Source | Rows | Coverage |
| --- | ---: | --- |
| Archived whole-sentence runs | 1,028 | 324 uncapped x-vector candidates, 162 capped x-vector clips, 542 continuation clips |
| Earlier patch collections | 324 | 52 provisional passes, 18 provisional failures, 254 unknown. All used the unconditioned pilot voice setting. |
| New two-voice patch pilot | 8 | WAV checks, ASR screening, and speaker similarity for all eight. One training prompt family. |

Use the [collection and inventory guide](../../ADAPTIVE_DATASET.md) to rebuild
the full inventory from its versioned inputs. The generated recordings and raw
hidden states are stored with the run on WATcloud. Four validation and four
test families are [reserved](../../configs/adaptive_dataset_heldout_prompts_v1.json)
for later collection. The pilot has no measured validation or test results.
