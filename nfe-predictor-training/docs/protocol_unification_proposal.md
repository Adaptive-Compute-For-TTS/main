# Proposal: one human quality protocol for the patch pilot

**Status: draft for Rababb and Shivani to agree. This file records no approval.**
Proposed version name: `watai-patch-quality-human-v1`.

The existing exports retain their actual initial protocol identifiers:
`rababb-human-listening-initial-test-v1` and
`rababb-human-listening-focused-initial-v1`. Their source data and reviews stay
immutable. Combined exploratory research has preserved both identifiers; it is
not an approved unified final training export.

## The difference to resolve

CSV 10 used a composite automatic intelligibility screen plus paired human
listening. Focused 2 preserves the actual human verdict even when that screen
would block the comparison. Eight reviewed p047 rows have this conflict: ASR
flags the tongue-twister reference, while Rababb explicitly passed its NFE-32
recording. This is a real policy difference, beyond a protocol-name change.

Proposed resolution: human listening determines perceptual quality. ASR,
NISQA and waveform differences flag cases for review and remain in the evidence.
An ASR disagreement requires recorded adjudication; it does not silently turn a
human Pass into Fail or Unknown. Technical invalidity, truncation or an unreliable
reference still needs resolution before comparative training use.

## Proposed listening rules

1. Play the reference and candidate with the prompt text. Listen to the target
   region with context and to the complete utterance. Each row changes one
   target patch; the other patches use 32. A row is not a label for every patch.
2. Pass when pronunciation/content, speaker continuity and naturalness meet the
   agreed requirement. Natural intonation variation is acceptable.
3. Fail for unnatural or meaning-changing intonation, wrong pronunciation or
   missing/repeated content, unintended voice changes, clicks, tremor or other
   clearly objectionable sounds. Record the actual defect in the notes.
4. Unknown for ambiguity, insufficient listening or an unreliable comparison.
   Unknown and unreviewed outcomes remain masked in supervised training.
5. Check reference acceptability explicitly. NFE 32 is not automatically Pass.
   Keep the candidate's raw listening judgment even if a reference is disputed;
   mark comparative eligibility unresolved until the reference is adjudicated.
6. Review the same reference waveform once where practical, identify it by its
   audio hash, and retain that single review's provenance. Any later mapping to
   repeated control rows must be explicit; repeated rows are not independent
   listening trials. The portable page skips repeated controls in its pending
   queue without creating labels for them.
7. Record the real reviewer, actual listening attestation, time, notes and exact
   experiment/audio/state/noise identities. Reviewer disagreements go to an
   adjudication queue; neither review is discarded automatically.

## Before a unified export

- Record both collaborators' agreement to the rules and version name, with the
  actual approval scope and date. Initial research approval is distinct from
  final quality-team approval.
- Adjudicate the eight ASR/reference conflicts in Focused 2 and any remaining
  reference uncertainty. Preserve the original decisions and the resolution.
- Export a new versioned dataset, rather than modifying either source snapshot.
  Include original protocol IDs, source/review hashes and adjudication evidence.
- Recheck every target's matched prefix/state/noise and audio identity. Preserve
  unreviewed budgets and the independent output heads; higher NFE is not assumed
  to pass when lower NFE passed.
- Split prompt families before fitting preprocessing, training or calibration.
  New complete adaptive trajectories need their own evaluation; the old
  single-patch intervention labels do not certify a mixed policy's quality.

## Collaborator update

On November 30, 2026, Rababb relayed Shivani's report that the shared CPU setup
passed all 194 tests on her Mac, both separate baselines exported checkpoints,
and three-seed family holdouts still missed many failures. This is a collaborator
report; this Windows agent did not execute those Mac tests. It confirms that
more reviewed coverage and quality evaluation are needed alongside working code.
