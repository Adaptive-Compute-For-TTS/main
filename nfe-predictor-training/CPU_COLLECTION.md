# Real patch collection on a Windows CPU

The pinned dots.tts runtime supports CPU inference with `precision="float32"`.
The collector now accepts `--device cpu` explicitly; the default remains CUDA.
CPU collection runs the actual pretrained model and unchanged eager Euler
executor. It keeps the mandatory recorder/reference equivalence check and
matched-state/noise checks. It generates real audio and unscored observations,
not synthetic fixture labels.

Use a **separate collection environment**, not the small MLP training environment
in [CPU_SETUP.md](CPU_SETUP.md). dots.tts and its text/audio dependencies are
needed here. The pinned Windows collection packages include CPU Torch and
torchaudio, with no CUDA libraries.

For an AMD Radeon RX 6650 XT on Windows, [ROCM_COLLECTION.md](ROCM_COLLECTION.md)
describes the separately tested GPU collection environment. It does not change
this CPU setup or the small MLP training environment.

## Windows setup (Python 3.11, x86-64)

From the monorepo root, in PowerShell, create a fresh environment and clone:

```powershell
py -3.11 -m venv .local/cpu-collection/.venv
.\.local\cpu-collection\.venv\Scripts\python.exe -m pip install "pip==25.3"
git clone --filter=blob:none --no-checkout https://github.com/studio-dots-ai/dots.tts.git .local/cpu-collection/dots.tts
git -C .local/cpu-collection/dots.tts checkout --detach 3cb6f94a571097b500038f1619959075282c5c98
git -C .local/cpu-collection/dots.tts apply ../../../gpu-executor/patches/dots_tts_scheduler_hook.patch
.\.local\cpu-collection\.venv\Scripts\python.exe -m pip install -r nfe-predictor-training/requirements-collection-windows-cpu.txt
.\.local\cpu-collection\.venv\Scripts\python.exe -m pip install --no-deps -e .local/cpu-collection/dots.tts -e gpu-executor -e wav-validation
.\.local\cpu-collection\.venv\Scripts\python.exe -m pip check
```

The pinned model revision is
`dots-studio/dots.tts-soar@2f9b3e18d70d670d4c701da2dc55ded5755815ce`.
Its model, vocoder and speaker files total about 5.2 GB on disk; float32
inference needs substantially more RAM. The validation machine has 64 GB RAM
and a Ryzen 9 5900X. Smaller-memory machines have not been validated.

Pynini has no official Windows wheel on PyPI. The collection requirements use
the CPython 3.11 Windows wheel published by
[billwuhao/pynini-windows-wheels](https://github.com/billwuhao/pynini-windows-wheels/releases/tag/v2.1.6.post1),
pinned by SHA-256. This is a Windows port, separate from the official Linux
package. No normalizer, model, or audio operation is replaced with a mock.

## Start with real-model validation

From the monorepo root:

```powershell
$env:HF_HUB_CACHE = Join-Path (Get-Location).Path '.local/cpu-collection/model-cache'
$env:PYTHONIOENCODING = 'utf-8'
.\.local\cpu-collection\.venv\Scripts\python.exe -u nfe-predictor-training/scripts/generate_patch_pilot.py --device cpu --precision float32 --cpu-threads 6 --model dots-studio/dots.tts-soar --checkpoint-id dots-studio/dots.tts-soar@2f9b3e18d70d670d4c701da2dc55ded5755815ce --limit-prompts 1 --limit-seeds 1 --target-patches 1 --budgets 4 32 --max-generate-length 100 --out-dir .local/cpu-collection/runs/cpu-smoke-v1
```

The first run downloads the immutable model snapshot unless cached. This small
check generates a fixed-NFE-32 reference, repeats it with the canonical executor
to verify exact waveform equivalence, and changes just one target patch to NFE
4. It should produce two observation rows (NFE 4 and 32) and real candidate/
reference WAVs. Any equivalence or matching failure stops useful collection;
it must be investigated rather than waived.

The generation cap of 100 is for the short smoke prompt. Any capped/truncated
recording is ineligible for a positive label. For the full pilot, use 500 and
remove the prompt, seed, target and budget limits, following
[PATCH_PILOT_README.md](PATCH_PILOT_README.md). CPU generation can take much
longer than CUDA, so measure the smoke run before launching the full pilot.

The CPU loader initializes the pinned runtime's lazy semantic-encoder and DiT
adapters before seeding, including when resuming from a cached reference.
Their QKV fusion constructs Linear layers and consumes CPU RNG
before copying trained weights; leaving this until after the first patch would
make the first request's noise differ from later requests. This preparation
keeps the same model math and retains exact canonical waveform verification.

`--cpu-threads` defaults to 1, matching the upstream CPU runtime. It is explicit
and recorded in the experiment identity; the example uses 6. Half precision is
refused on CPU. `CUDA_VISIBLE_DEVICES` is disabled in the standalone CPU process,
and metadata does not query a nonexistent CUDA device. Run it in a fresh process.

## Keep the evidence and label correctly

The output includes `experiment.json`, `equivalence.json`, per-run audio and
trace files, and `observations.unscored.jsonl`. The model revision, float32 CPU
device, thread count, source hashes, conditioning, seed, patch state/noise hashes
and audio digests are retained. Output directories are immutable experiment
identities; use a new directory after changing code or settings.

Quality outcomes stay null until scoring and paired review under an approved
protocol. The [dataset review guide](datasets/patch_pilot_v1/README.md) describes
the export to reviewed `patch-nfe-v2` labels. Successful CPU generation does not
automatically supply those judgments or train a valid quality predictor.

CPU float32 observations form a distinct collection context from CUDA bf16.
Do not silently pool them or claim they establish GPU behavior. Validate the
selected policy on the intended runtime and precision before deployment.
The CPU timing is collection cost, not evidence of GPU speedup.

Keep generated WAVs, observations, labels, model weights and training artifacts
local. The collection implementation, tests, package pins and documentation can
be pushed after real-model validation.

## Windows validation (2026-11-29)

The real model was run on a Ryzen 9 5900X with 64 GB RAM, Python 3.11.0,
Torch/torchaudio 2.8.0+cpu, float32, six Torch threads and `optimize=False`.

| Run | Generated patches | Audio duration | Generation wall time |
| --- | --- | --- | --- |
| Fixed NFE 32 reference | 17 | 2.72 s | 130 s |
| NFE 4 at patch 0, NFE 32 elsewhere | 21 | 3.36 s | 175 s |

The reference's full waveform SHA-256, patch schedule and sample rate matched
the unchanged canonical fixed-NFE executor exactly. Both observation rows had
identical incoming target state/noise, `matched_context=true` and no match
errors. Both WAVs passed the repository validator with no flags, no clipping,
no nonfinite samples and no generation-cap truncation. The observed working set
during generation was about 12 GiB. CPU Whisper and the existing WER/CER scorer
also ran locally; both clips had zero WER/CER under the current normalizer.

Replaying the cached reference in a fresh process also produced the exact same
17-patch waveform SHA-256. This checks the cold-process resume path separately
from the first-process collection check.

The software suite passed **182 tests**, with three optional tests skipped
(one external embedding-model test and two separate scorer integrations in the
small training environment). Collection and scoring used separate environments.

These are real audio/collection checks, not a trained predictor evaluation.
The two quality labels remain unknown pending paired listening and protocol
approval. Full-pilot collection and all later artifacts remain local.
