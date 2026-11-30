# Audio review handoff for Shivani

Prepared November 30, 2026. This package includes the complete original review
folder and the additional seed-44 collection, with current reviews preloaded.

File: `WATai_Shivani_Audio_Review_2026-11-30.zip` (212,983,947 bytes, about 213 MB).
SHA-256: `d96389bb805278603e361ce5f4f8379f0d668c606e91b2382d6f03d3f999a42c`.
The ZIP stays outside Git because it contains all 270 original WAV files. Upload
the archive as a file and share its download link with the collaborator.

## Listening on a Mac or Windows PC

1. Download and extract the entire ZIP.
2. Open its top-level `START_HERE.html` in a browser. Listening needs no Python,
   GPU, CUDA, Modal, account or payment method.
3. Enter your actual reviewer name and choose **Next unreviewed**. The queue
   starts with families that have no known labels. Listen to the reference and
   candidate with context and the complete utterance.
4. Mark Pass, Fail or Unknown, with notes for Fail/Unknown. Existing reviews keep
   their real reviewer and timestamp. A different reviewer must attest listening.
5. Download `listening_reviews_shared.csv` regularly and return that CSV for
   identity-checked merging. A partial review is useful; the whole queue need
   not be finished. If the browser cannot play a WAV, open its displayed file
   in an audio player.

The page contains all 324 observations: **52 Pass, 18 Fail and 254 unknown**.
There are 73 explicit reviews, including three Unknowns, and 251 unreviewed rows.
Repeated reference controls can be skipped for playback without creating labels
for their other rows. Every player plays a whole utterance; only the specified
target patch changed NFE. These are not whole-policy adaptive quality labels.

`source_original/` preserves the original audio-review folder unchanged.
`source_seed44/` contains the additional controlled collection. `evidence/`
contains exact CSV-10, Focused-2 and combined initial snapshots. Use the top-level
page for current reviews; the archived original page initially had blank labels.
The package's `SHA256.json` verifies all files. All 648 candidate/reference links
and waveform identities were checked, and isolated browser tests verified local
playback and the attestation controls. Browser decoding is not human listening.

## Protocol agreement

Read [the unification proposal](protocol_unification_proposal.md). The two source
protocols currently handle ASR/reference disagreement differently; eight reviewed
p047 rows expose that difference. The proposed common rules keep human listening
and automatic screens separate and require adjudication of disagreements.

The proposal records no approval. Existing protocol IDs, source data and human
judgments remain unchanged. A new unified training export should follow recorded
agreement and adjudication. Combined exploratory research so far retained both
protocol IDs and did not claim final protocol approval.

## Mac validation update

Rababb relayed Shivani's report that all **194 shared-branch tests passed on her
Mac**, both separate baselines exported checkpoints, and three-seed family
holdouts ran. This is a collaborator-reported result. The new research/state and
solver-feature tests were executed by this agent on Windows; no Mac execution
of that expanded suite is claimed.
