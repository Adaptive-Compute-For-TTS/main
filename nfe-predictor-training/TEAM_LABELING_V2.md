# Team listening campaign: nine NFE budgets

Start with **1,200 review assignments in 12 packs of 100**. There are 1,080
distinct patch/budget observations and 120 repeat assignments for independent
review. Each of 120 target contexts is tested at **4, 6, 8, 10, 12, 16, 20, 24,
and 32** evaluations. This is a research dataset, not a guarantee that the next
model will generalize reliably.

## For reviewers

1. Download your assigned `pack-XX.zip` from the private team release, or receive
   the same ZIP from Rababb. Extract the **whole ZIP**, then open
   `pack-XX/START_HERE.html` in Edge, Chrome, Firefox, or Safari.
2. Enter your real name or GitHub handle. Read and acknowledge the protocol.
   Use headphones if available, a quiet room and a comfortable fixed volume.
3. Listen to the reference and candidate. The displayed target is one 160 ms
   patch; use **Play target with context**, then listen to the whole recording
   for delayed effects or an altered ending. All other patches retain NFE 32.
   These are isolated interventions, not a fully mixed adaptive-policy test.
4. Mark reference acceptability separately. Mark the candidate **Pass**, **Fail**
   or **Unknown**. Natural intonation variation is acceptable. Unnatural or
   meaning-changing intonation, weird sounds, wrong/missing/repeated words,
   speaker discontinuity or unintended cutoffs are defects. Explain Fail and
   Unknown and select the relevant defect. Do not guess when uncertain.
5. Save each judgment. Take breaks; partial packs are useful. Export **CSV and
   JSON** regularly and when finished. Return these small files to Rababb;
   you do not need to return audio. Keep JSON for revision history.

No Python, GPU, server or payment is required for reviewing. Keep the extracted
folder together. Browser autosave is only a convenience: file-origin storage
varies across browsers, so exported files are your backup. To continue on another
machine, enter the same reviewer ID and restore your CSV or JSON. The tool
rejects files from different pack/audio/protocol snapshots. If browser playback
fails, you can listen to the actual WAVs externally, select external listening,
and explain this in your notes.

The page warns before closing or switching reviewer IDs with unexported work.
Use the export buttons before leaving, especially if a storage warning appears.

Candidate NFE values, train/test roles and repeated-review identities are hidden.
NFE 32 is a comparison anchor, not an automatic Pass. Nobody should copy another
reviewer's opinions. Actual playback and listening are attested by the reviewer;
this offline tool has no account identity verification.

## Assigning and distributing packs

The default output folder on Rababb's machine is
`Downloads/WATai_Team_Review_Nine_NFE_2026-12-03`.
`READY_STATUS.json` lists finished packs; unfinished packs are not distributed.
Use `ASSIGNMENTS.csv` to record who gets each pack. Pairs **01/02, 03/04, 05/06,
07/08, 09/10, 11/12 must go to different people**. Each pack contains 90 primary
tasks and ten checks drawn from its partner. One person can take several
unpaired packs, but prioritize several independent listeners. Finishing a pack
is not a speed contest.

Distribution repository:
<https://github.com/Adaptive-Compute-For-TTS/nfe-team-labeling> (private).
Release tag: `nine-nfe-v2-2026-12-03`. Only completed, checksum-verified ZIPs are
uploaded. Members need read access to that repository; organization membership
alone may not provide it. Rababb can grant the existing team access in GitHub or
share the unchanged ZIPs through an existing team Drive. No invitations or team
messages are sent automatically. Returned reviews and admin mappings stay local
or in private storage, not in the public demo repository.

Draft team message:

> We're collecting patch-level speech quality labels for our nine-budget NFE
> predictor. I'll assign you one 100-task pack from the private release. Extract
> the whole ZIP and open START_HERE.html; no install is needed. Read the protocol,
> listen with context, and mark Pass/Fail/Unknown. Natural intonation variation
> is okay; unnatural intonation or weird sounds count as defects. Export CSV and
> JSON and send them back to me. Partial progress is useful, so take breaks.

## Protocol and label integrity

The exact new campaign protocol is **`watai-team-patch-listening-v2.0`**; its
machine-readable text and SHA-256 live in `team_review/protocol.py` and every
pack. This is an operational proposal acknowledged by each listener. Creating
it does **not** record joint quality-team approval or unify the two old pilot
protocols. Old reviews are not copied into this campaign. Approval status remains
false until the team actually agrees.

Returned reviews bind the pack, protocol, candidate/reference PCM hashes and
pre-patch state/noise hashes. CSV and JSON copies of the same review revision
deduplicate. Different listeners' repeat votes check agreement; they do not
become additional training observations. Disagreements, uncertain/bad references
and contradictions with technical validity remain masked as Unknown pending
actual listening adjudication. Unknown is never coerced to Fail.

From `nfe-predictor-training`, using the existing CPU environment:

```powershell
.\.venv\Scripts\python.exe -m team_review.packs --campaign artifacts/team-nine-nfe-v2 --output C:/Users/Rababb/Downloads/WATai_Team_Review_Nine_NFE_2026-12-03
.\.venv\Scripts\python.exe -m team_review.merge --campaign artifacts/team-nine-nfe-v2 --packs C:/Users/Rababb/Downloads/WATai_Team_Review_Nine_NFE_2026-12-03 --reviews returned/reviewer-a.csv returned/reviewer-b.json --output artifacts/team-nine-nfe-merged-01
```

Use a new output folder for each merge. Preserve original returned files. Inspect
`merge_report.json`, counts by budget, independent agreement and
`adjudication_queue.jsonl`. Optional `--adjudications decisions.jsonl` requires
actual listener evidence and the exact protocol version/hash. A decision has
`kind` (`reference` or `candidate`), the queue's `key`, `verdict`, `reviewer_id`,
timezone-aware `reviewed_at`, `notes`, `listening_attested: true`,
`protocol_version`, and `protocol_sha256`. Do not generate judgments from WER,
waveforms, model scores or a filename.

The merge exports `observations.training_v2.initial_research.jsonl` with the
full review record and `observations.train_val_only.jsonl` with test outcomes
masked. Administrators can access the raw test labels; this is procedural
separation, not encryption. Keep test labels out of iterative model selection.

## Training all nine outputs

The architecture already has nine output heads. The old released checkpoint
still supports only its reviewed budgets; its weights and metadata are untouched.
After collection finishes and genuine reviews have been merged:

```powershell
.\.venv\Scripts\python.exe -m team_review.train --campaign artifacts/team-nine-nfe-v2 --observations artifacts/team-nine-nfe-merged-01/observations.train_val_only.jsonl --output model_artifacts/team-nine-nfe-research-01
.\.venv\Scripts\python.exe -m pytest tests -q
```

This reuses the existing masked BCE trainer and three-seed MLP ensemble, causal
hidden-state capture, shared feature extractor, training-only PCA and feature
normalization. It exports Torch weights, a NumPy predictor, preprocessing,
metadata, hashes and a ZIP. All nine budgets need actual known training labels
(default execution minimum 25 each). That minimum is **not** a performance
certificate. Model scores are not calibrated by this command, and the export
remains research-only. Test outcomes are not used in fitting or this report.
Synthetic fixtures test the code path only; they are never listening evidence.

The new training default is a smaller **10 → 8 → 4 → 9** network in each of three
seeded members (507 parameters across the ensemble). This is a starting candidate
for 72 training contexts, not a selected best model. Compare it with
`--hidden-dims 64,32` (9,243 parameters) and existing feature
ablations on family-held-out validation. Select/calibrate a policy using only
validation, report budget-specific failure detection, accepted failures,
abstentions, Brier scores and compute saved, then evaluate once on frozen test
families. A future mixed adaptive rollout still needs its own human listening
review. A failed NFE 32 anchor must not be silently treated as a safe fallback.

`training_report.json` records actual Pass/Fail coverage and single-class budgets.
`validation_budget_report.json` reports budget-specific Brier scores and missed
failures, all nine fixed-budget baselines and an explicitly unselected threshold
sweep. Unknown selected outcomes remain visible. Comparable quality/cost rows
use the same fully reviewed contexts. The savings are nominal isolated-patch
NFE reductions, not measured end-to-end latency or mixed-rollout quality.

## Collection and reproducibility

`python -m team_review.plan --output artifacts/team-nine-nfe-v2` freezes the
plan. `python -m team_review.collect --help` documents collection paths. Actual
collection requires the separate teacher/executor GPU environment; CPU review,
tests and predictor training do not. The collector verifies canonical reference
equivalence and identical state/noise at each target, and records all artifacts.
It reuses authenticated completed clips after interruption. A file lock prevents
two collectors from owning the same campaign.

Verified reference prefix latents may be reused only after recomputing and
matching causal state and noise. This accelerates **data collection**. Cached
prefix work is not a deployed adaptive-policy speedup. A real-GPU smoke checked
all nine budgets and exact full-waveform NFE-32 replay before starting this run.
Generation identity pins source/checkpoint, precision and runtime. Do not change
the running collector or prefix-hook source mid-campaign.

The run uses the current unconditioned SOAR pilot voice and float16 teacher.
It does not establish cross-speaker or cross-checkpoint quality. The study design,
sample-size limits and optional 1,800-review expansion are in
[the research plan](docs/team_nine_nfe_research_plan.md).

For unattended operation use `python -m team_review.run --help` from the CPU
environment. Supply `--campaign`, `--output`, the separate `--gpu-python`, and
optionally `--repo`/`--tag` for the existing private release. The supervisor
attaches to workers already holding the campaign locks. It starts missing workers,
retries a limited set of transient GPU/network failures up to three times, and
stops on integrity errors. It holds Windows awake while running without changing
the power plan; the screen can sleep. Keep the computer plugged in and do not
close its lid or shut it down. `OVERNIGHT_STATUS.json`, `progress.json` and the
output folder's `WATCH_STATUS.json` record progress. Chat quota is not used by
these local processes. This does not schedule an automatic new chat turn.

Before final completion the packager runs an independent artifact audit. You can
also run it explicitly:

```powershell
.\.venv\Scripts\python.exe -m team_review.audit --campaign artifacts/team-nine-nfe-v2 --output artifacts/team-nine-nfe-v2/manual_audit.json
```

This verifies the grid, family assignments, actual target budget, unchanged
non-target schedule, state/noise/hidden hashes, reference replay evidence and
waveform integrity. It records cap hits for review; it never certifies listening
quality or invents labels.

For a journal from an active or resumed run, add `--allow-incomplete` to report
valid contexts whose remaining budgets are still pending. The background
packager uses this mode during collection; it still requires complete packs.
The final audit uses strict mode. Windows atomic metadata replacements retry
temporary file-sharing conflicts without truncating the live file.
