# Team labeling v2: implementation validation

Recorded 2026-12-03 and 2026-12-04 on Rababb's Windows machine. These checks validate code and
generation controls, not human speech quality or production model accuracy.

* Full CPU test suite after interruption-recovery fixes: **335 passed, 6 skipped**, 42.21 seconds.
* CPU dependency consistency: `python -m pip check` found no broken requirements.
* New review/campaign tests cover balanced family splits, all-nine budget grids,
  blinded 100-task packs, audio/protocol identity rejection, CSV/JSON deduplication,
  independent disagreements, uncertain references, actual adjudication evidence,
  assignment preservation, nine-head label coverage guards, train-only PCA,
  checkpoint/NumPy parity and isolated bundle prediction without Torch imports.
  The validation-report tests cover per-budget missed failures, non-monotonic
  outcomes, unknown selections and identical paired comparison denominators.
* Supervisor tests exercise a real cross-process lock on Windows, bounded behavior
  on integrity failure, completion checks and remote release digest validation.
  Synthetic review fixtures live only in test temporary directories and are
  explicitly marked; no fixture data is distributed as human reviews.
* A pre-existing native-comparison test exposed a timing-dependent assumption:
  identical float samples can have different WAV PEAK creation timestamps.
  Its assertion now compares each preserved file with its own original source,
  verifying the intended byte-preservation contract. The merger itself was not
  changed.
* JSDOM interface checks passed for 100-task navigation, protocol and playback
  gates, reference reuse, Fail explanations, Unknown/external listening,
  CSV quoted-newline restore, hash mismatch rejection, reviewer separation and
  exports after simulated local-storage failure, and warnings before closing or
  switching reviewer IDs with unexported work. Media was mocked. This is not
  an executed Edge/Safari listening test. Browser launch was blocked by automatic
  approval review in this session; no alternate launcher was used.

CPU environment: **Python 3.11.0**, **Torch 2.8.0+cpu**, **NumPy 2.2.6**,
**pytest 8.4.2**, **SoundFile 0.13.1**. No CPU requirement pins were changed.
These new tests were not executed on a Mac in this session.

## Real GPU generation smoke

Hardware: **AMD Radeon RX 6650 XT**, Windows, Torch **2.11.0+rocm10.0.0**,
HIP **7.15.26333**, float16, eager execution, one CPU thread, deterministic mode.
Teacher: `dots-studio/dots.tts-soar@2f9b3e18d70d670d4c701da2dc55ded5755815ce`.

The actual teacher generated the reference and all nine candidate budgets for
the last patch of “The kettle is already on the stove.”, seed 42. The reference
had 16 patches. Every candidate matched the reference's pre-target state/noise
and causal hidden hashes. The cached all-32 replay reproduced the full reference
PCM hash exactly:

`7d7e891412dba699a97cf1a0fb911c346d483679e51fc95607ad15216e0f25bd`

Canonical fixed-executor reference equivalence passed. Evidence is retained
locally under `artifacts/nine-budget-prefix-smoke-v2/`. The main campaign repeats
exact reference replay per prompt and validates every target's controlled context.
Prefix caching saves collection work only; it is not an adaptive inference
compute-savings measurement. No perceptual Pass/Fail was assigned by the smoke.

## Live collection and distribution

The collector, independent audit, packager, release uploader and supervisor have
been launched. Generation is a long-running task; this document does not assert
that all 1,080 observations or all 12 packs were already complete when committed.
Read live `progress.json`, `OVERNIGHT_STATUS.json` and the Downloads
`WATCH_STATUS.json`/launch page for current counts. The final complete audit is
written to the Downloads `admin/CAMPAIGN_AUDIT.json`.

The private repository was created and its visibility verified. The real protocol
and instructions were uploaded, and GitHub's SHA-256 asset digest matched the
local protocol file. Ready audio ZIPs are uploaded by the worker only after ZIP
CRC, size and SHA-256 verification; existing conflicting assets are not replaced.
All candidates remain Unknown until actual team listening reviews return.

## Interrupted-run recovery checks

A Windows read handle briefly prevented atomic replacement of `progress.json`.
Atomic metadata writes now retry native sharing/access conflicts with bounded
backoff. A regression test reproduces the real Windows handle behavior and checks
that the original file stays intact. Permanent errors remain visible.

After resuming, the journal may include cached rows from a partially completed
context. The active packager now validates those available observations and
reports their missing budgets instead of treating the pending grid as corrupted.
Duplicate budgets, changed audio and mismatched state/noise still fail. Final
audits remain strict and require the complete nine-budget grid. Review packs
still require all 100 assigned tasks before publication. The teacher, solver,
existing WAVs and issued review interfaces were not changed by these fixes.
