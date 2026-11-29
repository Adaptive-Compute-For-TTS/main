# Local collection validation: 2026-11-29

Real dots.tts audio was collected on Windows with the existing WatAI eager Euler
executor. This report covers collection integrity, not perceptual quality or a
deployment-ready predictor. Generated audio, labels, models and experiment
artifacts remain local.

| Batch | Backend | Prompts / seeds | Patch comparisons | Observation rows |
| --- | --- | --- | --- | --- |
| Original CPU pilot | Torch 2.8.0+cpu, float32, 6 threads | 12 / 1 | 36 | 144 |
| Full AMD pilot | Torch 2.11.0+rocm10.0.0, float16 | 12 / 2 | 72 | 288 |
| Short AMD bootstrap | Same ROCm environment | 6 / 1 | 12 | 48 |

Each batch tested budgets 4/8/16/32 while keeping every non-target patch at 32.
The full pilot used early/middle/late positions; the short bootstrap used
first/last positions. The AMD batches overlap and are not independent datasets.
CPU float32 and ROCm float16 are different contexts and must not be silently
pooled.

For every completed batch:

- The recorded fixed-NFE reference matched the unchanged canonical executor's
  complete waveform SHA-256, patch schedule and sample rate exactly.
- Every observation passed incoming-state/noise and preceding-patch checks.
- Candidate and reference audio sample hashes were verified against the WAVs.
- Every candidate row passed the existing WAV signal validator.
- The original scorer's quality labels remain null: no human listening verdict
  or quality-team approval was invented. WER/CER measurements are screening
  evidence, not direct perceptual assessments of a 160-ms patch.

The CPU batch used collection source `bd0d5acb04cdd5822fb4e716ddccec3986377926`;
the AMD batches used `be0a8685cba0c77ef2caef762c1352b28d736231`. The latter also
fixes cold-process CPU replay. The shared runtime was dots.tts source
`3cb6f94a571097b500038f1619959075282c5c98` with the repository scheduler patch,
and model `dots-studio/dots.tts-soar@2f9b3e18d70d670d4c701da2dc55ded5755815ce`.
Per-run identities retain source, checkpoint, conditioning, precision, seed,
hardware and audio digests.

## Environments and checks

The minimal CPU training environment remains Python 3.11.0, Torch 2.8.0+cpu,
NumPy 2.2.6, pytest 8.4.2 and SoundFile 0.13.1. The software suite passed
**182 tests**, with **0 failures and 3 optional skips**. The external embedding
model and separate scorer integrations account for those skips in that minimal
environment. Real collection/scoring ran in separate environments.

The optional AMD package lock was installed into a second clean Python 3.11
environment. All 102 locked external distributions installed; `pip check`,
Torch/torchaudio, dots.tts, fixed-NFE executor and WAV-validator imports passed.
ROCm reported the actual RX 6650 XT through PyTorch's `torch.cuda` API with
`torch.version.cuda=None` and HIP 7.15.26333. No NVIDIA CUDA installation was used.

The full 288-row AMD run observed 5.7 GiB peak allocated VRAM and 6.9 GiB peak
reserved VRAM. This is the measured eager float16 configuration on this PC,
not a VRAM guarantee for other settings. Windows commit budget also limits how
many teacher runtimes can load concurrently; see [ROCM_COLLECTION.md](ROCM_COLLECTION.md).

Collection requirements preserve the executor's existing Transformers 4.57.0
pin. PyPI marks it yanked for a packaging issue; it installed and ran in the
validated environments. This dependency is outside the minimal CPU training
environment. Pynini uses the SHA-pinned Windows port described in the setup
guides.

Apple Silicon training wheel availability was reviewed, but no Mac tests were
executed on this Windows machine. Cross-platform results may differ numerically.

Use [CPU_SETUP.md](CPU_SETUP.md) for shared MLP training,
[CPU_COLLECTION.md](CPU_COLLECTION.md) for CPU audio collection, or
[ROCM_COLLECTION.md](ROCM_COLLECTION.md) for the tested AMD collection setup.
