# Additional actual listening reviews: CSV 7

This versioned snapshot incorporates `listening_reviews (7).csv` saved by Rababb
on 2026-11-30. It adds 11 actual Pass reviews to the earlier CSV-5 snapshot and
retains both Fail reviews and the explicit Unknown. One existing Pass was
re-attested with a newer timestamp; its verdict did not change.

**288 observations: 38 Pass, 2 Fail, 248 unknown outcomes.** Forty-one rows have
explicit listening decisions, including one Unknown; 247 rows remain unreviewed.
Known labels span 11 comparison contexts and two prompt families. There is still
no reviewed NFE-4 failure. Automatic scores did not fill any missing label.

The exact protocol remains **`rababb-human-listening-initial-test-v1`**, with
user authorization for initial testing only. Final quality-team approval is
absent. This is not an independent final-test set or a quality-safe model release.

- `observations.training_v2.jsonl`: measured observations with attested listening
  evidence and nulls for unknowns. Audio paths resolve against the original
  `WATai_Patch_Pilot_Review_2026-11-29` folder.
- `human_review_evidence.csv`: the exact source CSV, including bound waveform,
  experiment, state/noise identities, reviewer and timestamps.
- `quality_protocol.initial_testing.json`: existing initial-testing scope.
- `snapshot_report.json`: all 240 original WAVs and matched prefixes rechecked;
  reproducible CPU train-only smoke, checkpoint and NumPy export checks.
- `manifest.json`: exact file hashes. Git attributes preserve the source bytes
  across Windows and macOS checkouts.

From `nfe-predictor-training/`, after following [CPU_SETUP.md](../../../../CPU_SETUP.md):

```powershell
.\.venv\Scripts\python.exe scripts/train_partial_review_smoke.py --observations datasets/patch_pilot_v1/review_updates/2026-11-30_csv7/observations.training_v2.jsonl --output artifacts/csv7-smoke-new
```

On macOS replace the interpreter with `./.venv/bin/python`. This snapshot's
Windows smoke reduced training loss from 0.695092 to 0.509186 over 20 epochs;
repeated seeded weights and checkpoint reloads matched exactly on this machine.
Unknown logits had zero loss gradient. This is training-only verification,
without validation/test performance. No Mac execution is claimed.

The original CSV-5 handoff and frozen v1.1 model remain unchanged. This snapshot
is additional reviewed data for Shivani's experiments; the separately published
v1.1 weights were trained on the earlier 29 known labels.

Dataset SHA-256: `115ef94f2f843c02c7afbc2beafd1f3d6ef59fad0e153a3c1ff7381c4e3d9652`.
Source CSV SHA-256: `93a98a0d76345124adddf380c9f2205c8ca1c1b447d4800babd198aab3733dcf`.
