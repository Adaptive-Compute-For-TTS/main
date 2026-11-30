# Corrected listening reviews: CSV 9

Latest verified source in this snapshot: `listening_reviews (9).csv`. It contains
42 actual reviews: **33 Pass, 7 Fail, 2 Unknown**. The dataset retains all 288
measured observations, with **248 null outcomes**, including the two explicit
Unknowns and 246 unreviewed rows. Known labels span 11 contexts and two families.

Compared with CSV 7, six decisions were corrected and one new Pass was added.
These corrections replace the earlier decisions for the same exact audio:
three NFE-4 failures, three NFE-8 failures and one NFE-16 failure are now recorded.
The source evidence is preserved without changing the older CSV-5/CSV-7 versions.

Three contexts now have an actual NFE-4 Fail and a higher-budget Pass. Among
the tested budgets, their lowest observed passing budgets are 16, 32 and 32.
For one of the 32 cases, budgets 8 and 16 remain Unknown; do not infer that
they failed. No outcomes are invented for untested budgets.

The protocol remains **`rababb-human-listening-initial-test-v1`**, for
user-authorized initial testing. Rababb explicitly clarified that unnatural or
meaning-changing intonation is a failure and natural variation is acceptable.
That clarification is recorded in `quality_protocol.initial_testing.json`.
**Final quality-team approval is not recorded.**

- `observations.training_v2.jsonl`: measured patch observations and the latest
  attested listening decisions; unknowns remain masked.
- `human_review_evidence.csv`: exact CSV 9, with bound identity and timestamps.
- `prior_csv8_evidence.csv`: preceding correction evidence, retained separately.
- `snapshot_report.json`: changes from CSV 7 and actual CPU smoke results.
- `manifest.json`: exact file hashes, preserved across Git checkouts.

All 240 original WAVs, matched prefixes and state/noise identities were rechecked.
Audio paths resolve against `WATai_Patch_Pilot_Review_2026-11-29`, outside Git.
No automatic acoustic score filled a missing listening judgment.

After [CPU_SETUP.md](../../../../CPU_SETUP.md), from `nfe-predictor-training/`:

```powershell
.\.venv\Scripts\python.exe scripts/train_partial_review_smoke.py --observations datasets/patch_pilot_v1/review_updates/2026-11-30_csv9/observations.training_v2.jsonl --output artifacts/csv9-smoke-new
```

On macOS replace the interpreter with `./.venv/bin/python`. Actual Windows
20-epoch train-only loss decreased from 0.702094 to 0.560828; repeat weights,
checkpoint reload and NumPy export were verified, with zero masked-logit loss
gradient. This is not independent quality validation. No Mac tests were executed.

The old v1.1 model was trained on now-superseded decisions. Its experimental
policy selects three reviewed failures when evaluated against CSV 9. Older
zero-failure audit tables describe their original label snapshot only.
The separate CSV-9 research candidate uses corrected labels but still does not
demonstrate a validated quality–compute improvement.

Dataset SHA-256: `05930bcd64e631546c81494c793026f61776f82e5649152f769a9c47a18b6bd7`.
CSV-9 SHA-256: `e4a6a34a10842d497e7e871729b873ca0834f0c2bcd0050d7d427a1b58f54ed0`.
