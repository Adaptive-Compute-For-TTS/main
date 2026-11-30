# Shivani's initial patch-pilot handoff

This is the **partial, human-reviewed initial-testing dataset**, not the final
team-approved quality dataset. Exact initial-testing protocol:
**`rababb-human-listening-initial-test-v1`**. Its criteria and approval scope are
recorded in [quality_protocol.initial_testing.json](quality_protocol.initial_testing.json).

## What is complete

| Step | Evidence and status |
| --- | --- |
| GPU smoke: one prompt, seed, target; NFE 4/32 | Passed on AMD RX 6650 XT using ROCm, without NVIDIA CUDA. The two audio pairs also appear byte-identically in the larger pilot and received actual human Pass reviews. |
| Canonical reference equivalence | Exact reference audio hash and schedule match; see [executor_equivalence.json](executor_equivalence.json). |
| Matching state/noise and audio integrity | All 288 observations checked against their original traces and 240 unique WAVs. Per-row hashes are retained in the dataset. |
| Larger pilot | 12 prompts, two seeds, three target positions, NFE 4/8/16/32: 288 observations. |
| Paired listening | Rababb reviewed 30 rows: **27 Pass, 2 Fail, 1 Unknown**, from two prompt families. Another 258 rows remain unreviewed. |
| Partial export | [observations.training_v2.jsonl](observations.training_v2.jsonl): 27 true, 2 false, **259 null** outcomes. |
| Protocol approval | User authorized small initial testing. Final quality-team approval has **not** been recorded. |

[human_review_evidence.csv](human_review_evidence.csv) preserves the latest
`listening_reviews (5).csv` exactly, including the failure notes. The explicit
Unknown and every unreviewed outcome remain null. Automatic ASR checks do not
replace listening: both human failures remain failures even though automatic
intelligibility screening passed. No outcomes are inferred at untested budgets.

[handoff_manifest.json](handoff_manifest.json) records file hashes and coverage;
[collection_identity.json](collection_identity.json) and
[rocm_runtime.json](rocm_runtime.json) identify the collection runtime. The
runtime uses PyTorch's `cuda` device API for AMD ROCm; this does not require an
NVIDIA GPU to consume these observations or train on CPU.

## Run the existing MLP on CPU

Follow [CPU_SETUP.md](../../../CPU_SETUP.md) first: native **Python 3.11** and
the pinned CPU requirements on both Windows and Apple Silicon macOS. No GPU,
dots.tts, Modal account, model download or audio download is required for this
training smoke test. From `nfe-predictor-training/`:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe scripts/train_partial_review_smoke.py --output artifacts/partial-review-smoke-v1
```

On macOS:

```bash
./.venv/bin/python -m pytest tests -q
./.venv/bin/python scripts/train_partial_review_smoke.py --output artifacts/partial-review-smoke-v1
```

Use a new output directory for each run. This command reuses the existing
six-input/nine-output MLP, feature extractor, normalizer, seeded loader, masked
BCE and Adam. It trains for 20 epochs with seed 42 and saves `checkpoint.pt`,
`model.npz`, `metadata.json`, `preprocessing.json` and `report.json` locally.
Unknown labels contribute zero loss gradient. Windows training loss decreased
from 0.697439 to 0.539242; same-machine repeated training produced identical
weights. Training loss is not a held-out quality result. macOS compatibility was
reviewed; this run was **not executed on a Mac**, and cross-platform results may
not be bit-for-bit identical.

Only two prompt families have known labels, so this command intentionally runs
**training only**, with no validation/test metrics, final model selection or
serving policy. Do not split patches from the same prompt across partitions to
create artificial validation coverage. The full grouped experiment pipeline
still requires a reviewed dataset with sufficient family and failure coverage
and the exact approved protocol name. These smoke weights are not deployment
ready and do not establish which NFE budgets reliably preserve quality.

## Audio and provenance

Audio is excluded from this dataset handoff. Rababb's separate
[model/research branch](https://github.com/Adaptive-Compute-For-TTS/main/blob/rababb/feature/nfe-predictor-training/nfe-predictor-training/RABABB_HANDOFF.md)
contains the small frozen model package and completed diagnostic reports.
Dataset paths such as
`audio/p001/...` resolve against the portable
`WATai_Patch_Pilot_Review_2026-11-29` review folder, held locally by Rababb; they
are not included in this Git checkout. Independently listening requires that
separate audio package. The original Windows model-cache path inside the
generation configuration is historical provenance, not a training requirement;
do not rewrite it because the experiment identity binds that configuration.

The manifest hashes preserve exact source bytes on Windows and macOS through
the included `.gitattributes`. The protocol remains explicitly initial-testing
only until the quality team records actual approval.

The [initial model and feature experiment report](../../../docs/partial_review_experiments.md)
contains the follow-on CPU fits, failure/compute analysis and Tony numerical
integration checks. It preserves this dataset's partial-review scope.
