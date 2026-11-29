# Optional AMD GPU collection on Windows

An AMD Radeon RX 6650 XT can run the pinned dots.tts model through ROCm PyTorch
without NVIDIA CUDA. This was tested on Windows with the existing AMD driver
32.0.21045.29003. Use this separate environment for audio collection; keep the
small CPU MLP environment in [CPU_SETUP.md](CPU_SETUP.md) unchanged.

The validated pair is Torch and torchaudio **2.11.0+rocm10.0.0**, Python **3.11.0**,
and the `gfx1032` device packages from AMD's stable index. The pinned dots.tts
release checks that Torch/torchaudio minor versions match. Installing the latest
Torch with an older torchaudio does not satisfy that check.

## Install

From the monorepo root in PowerShell:

```powershell
py -3.11 -m venv .local/rocm-collection/.venv
.\.local\rocm-collection\.venv\Scripts\python.exe -m pip install "pip==25.3"
git clone --filter=blob:none --no-checkout https://github.com/studio-dots-ai/dots.tts.git .local/rocm-collection/dots.tts
git -C .local/rocm-collection/dots.tts checkout --detach 3cb6f94a571097b500038f1619959075282c5c98
git -C .local/rocm-collection/dots.tts apply ../../../gpu-executor/patches/dots_tts_scheduler_hook.patch
.\.local\rocm-collection\.venv\Scripts\python.exe -m pip install -r nfe-predictor-training/requirements-collection-windows-rocm.txt
.\.local\rocm-collection\.venv\Scripts\python.exe -m pip install --no-deps -e .local/rocm-collection/dots.tts -e gpu-executor -e wav-validation
.\.local\rocm-collection\.venv\Scripts\python.exe -m pip check
.\.local\rocm-collection\.venv\Scripts\python.exe -c "import torch; assert torch.version.hip and torch.cuda.is_available(); print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))"
```

PyTorch uses its `torch.cuda` device API for ROCm too. Therefore the collector's
`--device cuda` selects this AMD GPU when run with the ROCm build. Check that the
printed GPU is the intended AMD card and the Torch version contains `+rocm`.
Do not install these packages into the CPU training or CPU collection environment.

## Validate actual audio first

```powershell
$env:HF_HUB_CACHE = Join-Path (Get-Location).Path '.local/rocm-collection/model-cache'
$env:PYTHONIOENCODING = 'utf-8'
$env:HIPBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
.\.local\rocm-collection\.venv\Scripts\python.exe -u nfe-predictor-training/scripts/generate_patch_pilot.py --device cuda --precision float16 --model dots-studio/dots.tts-soar --checkpoint-id dots-studio/dots.tts-soar@2f9b3e18d70d670d4c701da2dc55ded5755815ce --limit-prompts 1 --limit-seeds 1 --target-patches 1 --budgets 4 32 --max-generate-length 100 --out-dir .local/rocm-collection/runs/smoke-v1
```

The model snapshot downloads on first use (about 5.2 GB). The mandatory exact
canonical-waveform check and all incoming-state/noise checks still apply.
Never waive those checks to collect more rows. Follow [PATCH_PILOT_README.md](PATCH_PILOT_README.md)
for the full plan, scoring and review. For full collection use a new output
directory, remove the smoke limits, and use `--max-generate-length 500`.

ROCm float16 observations are a separate context from CPU float32 or NVIDIA
CUDA bf16 observations. Keep backend, dtype, model revision, seed, conditioning,
source hashes and exact audio identity with the data. Do not silently pool them.

## Validation on this PC

The real-model smoke produced two matched observations. Its fixed-NFE-32
reference (16 patches, 2.56 seconds) matched the unchanged canonical executor's
waveform SHA-256 exactly. The one-patch NFE-4 candidate had 17 patches and 2.72
seconds of audio. Both WAVs passed validation and had zero WER/CER under the
existing scorer. This is a collection check, not predictor-quality validation.

Peak allocated GPU memory was 5.4 GiB; peak reserved GPU memory was 5.6 GiB.
The subsequent full 288-row pilot peaked at 5.7 GiB allocated and 6.9 GiB
reserved; see [COLLECTION_VALIDATION.md](COLLECTION_VALIDATION.md).
The first reference took 57 seconds including first-use kernel work; a repeated
warm reference took 18 seconds. The different precision and patch count mean
these timings are not a controlled CPU/GPU speedup benchmark. New vocoder
lengths can incur additional first-use kernel work.

Windows commit limit matters as well as free RAM. Loading a third teacher model
alongside two CPU collectors caused a native Torch allocation crash on this
64-GB machine. One CPU collector plus the ROCm model succeeded after releasing
the optional second CPU runtime. No driver, page-file or permanent power-plan
change was needed.

The requirements also installed in a second clean Python 3.11 environment,
with `pip check` and all runtime/executor/validator imports passing. They retain
the executor's existing Transformers 4.57.0 pin, which PyPI marks yanked for a
packaging issue; installation and actual generation succeeded here. This pin
is separate from the minimal CPU training requirements.

This guide covers the tested Windows AMD configuration only. CPU model training
still uses Python 3.11 and `requirements-cpu.txt`; macOS training compatibility
is reviewed separately and was not executed on this Windows PC.

Keep generated audio, labels, models and experiment outputs local. This optional
collection setup does not approve perceptual-quality labels or provide a serving
policy. The user-authorized automated research baseline remains a separately
defined objective target, with no claim that human listening occurred.

AMD's [TheRock support table](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md)
and [package instructions](https://github.com/ROCm/TheRock/blob/main/RELEASES.md)
describe current ROCm device support and its separate Windows package index.
