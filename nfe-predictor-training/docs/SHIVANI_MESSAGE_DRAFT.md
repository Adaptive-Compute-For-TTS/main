# Message to copy to Shivani

Hey Shivani! Thanks for testing the CPU setup and checking the holdout results.
I've packaged both original audio-review folders, the current reviews, and the
remaining unknown outcomes here: **[paste your Drive/OneDrive link]**.

Please download and extract the entire ZIP, then open `START_HERE.html`.
There is no GPU or Python requirement for listening. The current 73 explicit
reviews are preloaded; 251 rows are still unreviewed. Enter your own reviewer
name, listen to the reference and candidate, then export the CSV when done.
Each comparison changes one target patch; its player contains the full utterance.

The latest dataset and the protocol-unification proposal are pushed to
`feature/nfe-predictor-training`:
https://github.com/Adaptive-Compute-For-TTS/main/blob/feature/nfe-predictor-training/nfe-predictor-training/docs/protocol_unification_proposal.md

The proposed rule allows natural intonation variation, but treats unnatural
intonation, changed meaning, artifacts and voice changes as failures. Could
you review it before we export one unified-protocol dataset? The two original
protocol IDs are preserved for now. Eight focused outcomes also need
adjudication because the human reference verdict and old ASR screen disagree.

I'm continuing the patch-state model experiments on
`rababb/feature/nfe-predictor-training`, separate from your model branch. The
new research candidate uses causal LLM hidden state as well as text and patch
index. I will share the measured adaptive audio demo and error analysis too;
the initial development results are not final quality validation.

# Sending the audio ZIP

The local file is:

`C:\Users\Rababb\Downloads\WATai_Shivani_Audio_Review_2026-11-30.zip`

It is 212,983,947 bytes. Upload it to Drive or OneDrive, share it with Shivani's
email, then paste its sharing link into the message above and send that on
Discord. In Drive, use **Share**, enter her email, choose **Viewer**, and copy
the link. [Google's sharing instructions](https://support.google.com/drive/answer/2494822)
describe access and download settings. She should download the ZIP rather than
try to run the HTML from a cloud preview.

No upload or outbound message has been performed by this agent.
