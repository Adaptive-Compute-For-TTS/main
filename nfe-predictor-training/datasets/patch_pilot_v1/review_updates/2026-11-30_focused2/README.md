# Focused listening CSV 2: actual seed-44 patch reviews

Rababb supplied `listening_reviews_focused (2).csv` on November 30, 2026.
Its 24 attested decisions add **15 Pass and 9 Fail** across six controlled
patch contexts in p010, p037 and p047. Twelve of the 36 collected outcomes
remain unknown. These are new audio trajectories, not relabeled old recordings.

Each player played the complete utterance; only the specified target patch
changed NFE. The prefix and all other patches used 32. Candidates at each
target share verified pre-patch state and sampled noise. Native collection
exited zero and the canonical reference waveform matched exactly.

Protocol identifier: `rababb-human-listening-focused-initial-v1`. This records
user-authorized initial listening tests, **not final quality-team approval**.
Natural intonation variation is acceptable; unnatural or meaning-changing
intonation fails. The CSV's individual verdicts and notes are preserved.

The p047 tongue-twister reference exceeded the exploratory ASR WER cutoff,
although Rababb passed its reference audio. Eight reviewed rows therefore
disagree with the old automatic composite gate. This snapshot keeps the
explicit human quality verdict and records `automatic_policy_outcome`, reason
and disagreement separately. ASR errors do not silently erase or replace the
listening verdict. The original CSV-10 dataset and policy are unchanged.

`manifest.json` binds the exact CSV bytes and exported JSONL. Raw audio and
traces remain in the local controlled collection / portable review package;
waveform hashes identify the reviewed assets. No new verdict was supplied by
an agent. This targeted sample is correlated and not a representative final
quality test.
