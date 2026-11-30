# Tonight's final listening snapshot: CSV 10

Rababb explicitly designated `listening_reviews (10).csv` as the final review
file for the night. It has **49 actual reviews: 37 Pass, 9 Fail, 3 Unknown**.
All 288 measured observations remain in the export: **242 outcomes are null**,
including three explicit Unknowns and 239 unreviewed rows. Known outcomes span
13 controlled comparison contexts and three families: p001, p004 and p010.

| Tested budget | Human Pass | Human Fail | Unknown outcomes |
| --- | ---: | ---: | ---: |
| 4 | 8 | 5 | 59 |
| 8 | 7 | 3 | 62 |
| 16 | 10 | 1 | 61 |
| 32 | 12 | 0 | 60 |

The five NFE-4 failures include unnatural intonation/tremor and voice changes.
Four contexts have an actual NFE-4 Fail and a higher-budget Pass. Another
NFE-4 failure in the price-prompt family has no reviewed higher-budget outcome
yet; no outcome is inferred for it. A missing failure at NFE 32 is not replaced
with an invented one.

The exact protocol remains **`rababb-human-listening-initial-test-v1`**. Rababb
clarified that unnatural or meaning-changing intonation fails and natural
variation is acceptable. The protocol file records this clarification for
initial testing. **Final quality-team approval has not been recorded.**

The export revalidated the original waveform hashes, 240 WAVs, matched prefixes,
state/noise identities and canonical reference equivalence. Corrected decisions
supersede earlier decisions for the same audio. Earlier snapshots remain intact.
Automatic WER/naturalness/spectral measurements never fill a human label.

- `observations.training_v2.jsonl`: current measured patch observations and masks.
- `human_review_evidence.csv`: exact CSV 10, bound to audio/context identities.
- `prior_csv9_evidence.csv`: preceding review evidence, retained separately.
- `quality_protocol.initial_testing.json`: exact initial-testing scope.
- `snapshot_report.json`: review changes from CSV 9 and actual CPU smoke checks.
- `manifest.json`: file hashes; scoped Git attributes preserve source bytes.

After [CPU_SETUP.md](../../../../CPU_SETUP.md), from `nfe-predictor-training/`:

```powershell
.\.venv\Scripts\python.exe scripts/train_partial_review_smoke.py --observations datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/observations.training_v2.jsonl --output artifacts/csv10-smoke-new
```

On macOS use `./.venv/bin/python`. Actual Windows 20-epoch train-only loss fell
from 0.706943 to 0.571350. Repeat weights and checkpoint reload matched exactly;
NumPy export and zero gradients for masked logits were verified. These are
engineering checks, not held-out quality performance. No Mac tests were run.

The old v1.1 model's experimental policy selects **four reviewed failures**
against CSV 10. The corrected research candidate is evaluated separately; it
does not establish quality-safe compute savings. Old zero-failure tables refer
only to their original, now-superseded review snapshot.

Audio paths resolve against `WATai_Patch_Pilot_Review_2026-11-29`, outside Git.
Audio and GPU inference are unnecessary for CPU training on the exported data.

Dataset SHA-256: `1d492c25fc01d8fa32016026b1909571bcde57cd5d887fa8adcc38d6ba351517`.
CSV-10 SHA-256: `8774c510d6c15cd536aa19b2d592fccae0be9e686ea25a392c80861b0843df31`.
