# Reusing the WatAI organization datasets

**We can reuse team prompts, features, experiment code, audio diagnostics and
hard-case leads. The checked archives do not provide an additional compatible
reviewed dataset for directly training this patch-level predictor.**

Checked on 2026-11-30: eight relevant organization repositories at recorded
commits and 27 fetched branches of the monorepo. This does not cover unpublished
teammate files or external storage. The only measured human-labeled
`patch-nfe-v2` file found in those monorepo branches was our existing
`datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl`.
That partial initial-testing dataset is already used by the current model.

After this pinned-source inspection, Rababb's newer review snapshots were
published separately. [CSV 10](../datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/README.md)
now supplies 37 Pass, 9 Fail and 242 unknown outcomes from the same original
collection; it is not an additional independently collected organization dataset.

| Team source | What was found | How we can use it |
| --- | --- | --- |
| [Afreed's feature branch](https://github.com/Adaptive-Compute-For-TTS/main/tree/de6196c3f65b32de50526edde9ed4bb0b8eeab40/nfe-predictor-training) | Feature extraction, embeddings, PCA, ablations and collection code; the patch example has `record_status: planned`, placeholder hashes and null labels | Reuse the implementation, which our pipeline already does; the example is not measured training data |
| [Eason's experiment framework](https://github.com/Adaptive-Compute-For-TTS/main/blob/e693a3c70f378ad53ab10ba07a2773dbdc54ce2c/framework/data.py) | Synthetic data generator, an artificial `hidden_proxy`, and a real-data loader that raises `NotImplementedError`; no framework dataset artifact found in this branch | Reuse experimental methods and software fixtures; synthetic outcomes and `hidden_proxy` are not speech-quality evidence or captured LLM states |
| [Published quality labels](https://github.com/Adaptive-Compute-For-TTS/main/blob/1f5bc3cc1169d6d011782a1da0a7ba769be3e76a/quality-evals/labels/README.md) | 486 full-utterance clips, 54 requests, 9 budgets; provisional request-level labels; 3 actual listening verdicts | Find promising prompts and compare diagnostics; do not copy each clip's verdict to its constituent patches |
| [watai_exp archived audio](https://github.com/Adaptive-Compute-For-TTS/watai_exp/blob/1ef680cf2240f9ed2fa43c5fa3d1189da4ee3433/experiments/clean_samples/README.md) | Full-utterance NFE sweeps and selected samples; documented continuation contamination and capped long clips | Review historical failure modes and select fresh collection prompts; keep conditioning, precision and cap differences explicit |
| [tts_eval_org](https://github.com/Adaptive-Compute-For-TTS/tts_eval_org/tree/810fa7520d7b89142f98bfcd3889172f4717a704/runs) | ASR transcripts, WER/CER and whole-clip scoring artifacts | Reuse scoring evidence while accounting for ASR errors; no controlled patch labels were found |
| [ml-evals baseline](https://github.com/Adaptive-Compute-For-TTS/ml-evals/blob/7eb518f737f91e691e6ee870c5f2316e65c428c2/baselines/soar_steps10_seed42/config.json) | 54-prompt, single-step-budget baseline with latency/audio hashes; no reviewed quality targets | Runtime and prompt reference; not a multi-budget patch-label dataset |
| [Shared prompts](https://github.com/Adaptive-Compute-For-TTS/prompts/tree/904a0b158602e6e87b23f46fa4ef99fb4739641f) | Prompt text and category metadata | Already reused for our controlled patch collections |

The other inspected repositories (`adaptive-nfe`, `GpuTelem`, `kernel-profiling`
and `dots-tts-kv-analysis`) provide executor, profiling, telemetry or analysis
code. Their checked main trees did not expose reviewed patch-quality datasets.
See the [machine-readable source audit](results/team_dataset_source_audit_2026_11_30.json)
for pinned revisions and exact published label counts.

## Why a clip verdict cannot be copied onto every patch

A failing ten-patch clip may contain one bad patch and nine acceptable patches.
Giving all ten the same failure target invents nine labels. Also, a whole
utterance generated at NFE 4 follows a different evolving trajectory from an
utterance generated at NFE 32. A matching seed alone does not establish matched
incoming hidden states, sampled noise and prefixes for a particular patch.

The current training target needs one controlled patch intervention: keep the
same incoming state/noise and earlier patches, vary the target budget, and run
the remaining patches under the documented reference policy. Then review the
candidate/reference audio with patch context. Preserve unknowns and the exact
review protocol. This is what our patch collector and strict data loader check.

The request-label archive reports 274 passes, 45 failures and 167 unknowns,
under `request-intelligibility-unapproved-v1` with `team_approved: false`.
Only two passes and one failure are actual listening overrides. Those counts
must not be presented as 319 human-reviewed outcomes. Its maintainers found
Whisper errors in two of the three manually checked automatic failures.

## Reuse that helps the current failure search

The request targets identify p022 (lowest observed passing budget 10), p023
(32), p043 (10, with lower budgets censored/unknown), and p019/p050 (no passing
candidate, possibly ASR errors) as useful leads. These are **prompt-selection
signals**, not newly approved labels. Existing NFE-4 patch recordings for p010
and p013 also show large paired naturalness drops and are queued for listening.

Fresh collection must retain matched state/noise, hashes, a canonical executor
equivalence check, nontruncated audio, exact conditioning/checkpoint details and
human review evidence. Final protocol approval is still required for final
quality-validation claims. A new dataset must keep prompt families separate
across train, calibration and final test; exploratory failure mining cannot be
reported as representative final-test performance.

No legacy full-utterance target was imported into the patch model, and no
automatic score was converted into a human label by this audit. The existing
MLP, shared extractor and training framework remain the implementation.
