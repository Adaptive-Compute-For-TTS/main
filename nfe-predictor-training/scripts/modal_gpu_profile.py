"""Where does a dots.tts request spend GPU time, and how busy is the GPU inside each stage? (Modal, L40S)

Two measurements on the stock optimized path (optimize=True, bf16, torch.compile reduce-overhead):

1. Stage breakdown per NFE: dots.tts's own profiler (runtime.generate(profile_inference=True)) gives
   seconds per stage (FM = the DiT ODE, LLM, vocoder, encoders), synchronized at stage boundaries.
   Unprofiled wall time is reported beside it, since the syncs add overhead.
2. GPU busy fraction per stage at one NFE: torch.profiler with each dots.tts stage mirrored as a
   record_function range. Busy = union of CUDA kernel intervals inside the range / range wall time.
   Low busy time inside FM means launch gaps and bubbles, which is what a megakernel would remove.

    MODAL_PROFILE=... modal run nfe-predictor-training/scripts/modal_gpu_profile.py
    modal volume get nfe-patch-pilot gpu_profile/ ./
"""
from __future__ import annotations

from pathlib import Path

import modal

REMOTE = "/root/repo"
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path(REMOTE)
MODEL = "dots-studio/dots.tts-soar"
DOTS_REVISION = "3cb6f94a571097b500038f1619959075282c5c98"
TEXT = ("The scheduler decides how many denoising steps each patch of audio receives, so easy parts of a "
        "sentence can be cheaper than hard ones.")  # Tony's slot-cache sentence
NFES = (4, 8, 16, 32)
TRACE_NFE = 8
RUNS = 3
IGNORE = [".venv", "**/.venv", "**/__pycache__", "runs", "**/*.egg-info", ".pytest_cache"]

# Same layers as modal_patch_pilot.py, so Modal reuses the built image.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .pip_install("torch==2.8.0", "torchaudio==2.8.0")
    .add_local_file(REPO / "gpu-executor/constraints.txt", f"{REMOTE}/gpu-executor/constraints.txt", copy=True)
    .add_local_file(REPO / "gpu-executor/pyproject.toml", f"{REMOTE}/gpu-executor/pyproject.toml", copy=True)
    .add_local_dir(REPO / "gpu-executor/src", f"{REMOTE}/gpu-executor/src", copy=True, ignore=IGNORE)
    .add_local_dir(REPO / "gpu-executor/patches", f"{REMOTE}/gpu-executor/patches", copy=True)
    .add_local_dir(REPO / "wav-validation", f"{REMOTE}/wav-validation", copy=True, ignore=IGNORE)
    .add_local_file(REPO / "quality-evals/speaker_sim/requirements-worker.txt",
                    f"{REMOTE}/quality-evals/speaker_sim/requirements-worker.txt", copy=True)
    .run_commands(
        "git clone -q https://github.com/studio-dots-ai/dots.tts.git /root/dots.tts",
        f"git -C /root/dots.tts checkout -q {DOTS_REVISION}",
        f"git -C /root/dots.tts apply {REMOTE}/gpu-executor/patches/dots_tts_scheduler_hook.patch",
        f"pip install /root/dots.tts {REMOTE}/gpu-executor {REMOTE}/wav-validation "
        f"-r {REMOTE}/quality-evals/speaker_sim/requirements-worker.txt -c {REMOTE}/gpu-executor/constraints.txt",
        "python -c 'import dots_tts, adaptive_nfe, wav_validation, faster_whisper'",
    )
    .env({"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "HF_HOME": "/hf"})
)

app = modal.App("nfe-gpu-profile", image=image)
runs = modal.Volume.from_name("nfe-patch-pilot", create_if_missing=True)
hf_cache = modal.Volume.from_name("nfe-patch-pilot-hf", create_if_missing=True)


def _mirror_stages_into_torch_profiler() -> None:
    """Wrap dots.tts's measure_inference so each stage is also a torch.profiler range."""
    import contextlib
    import importlib

    import torch

    import dots_tts.utils.profiling as prof

    original = prof.measure_inference

    @contextlib.contextmanager
    def measure(stage, **kwargs):
        with torch.profiler.record_function(f"stage:{stage}"), original(stage, **kwargs):
            yield

    for name in ("dots_tts.models.dots_tts.model", "dots_tts.modules.vocoder.vocoder_inference"):
        module = importlib.import_module(name)
        if getattr(module, "measure_inference", None) is original:
            module.measure_inference = measure


def _union_ms(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, float("-inf")
    for a, b in sorted(intervals):
        if b <= end:
            continue
        total += b - max(a, end)
        end = b
    return total / 1e3  # us -> ms


def _busy_by_stage(prof) -> dict:
    events = prof.events()
    def on_cuda(e) -> bool:
        return str(getattr(e, "device_type", "")).endswith("CUDA")

    ranges = [(e.name.split(":", 1)[1], e.time_range.start, e.time_range.end)
              for e in events if e.name.startswith("stage:") and not on_cuda(e)]
    # GPU work: kernels, memcpy, memset. Not the GPU-side copies of our own stage annotations.
    kernels = [(e.time_range.start, e.time_range.end, e.name) for e in events
               if on_cuda(e) and not e.name.startswith("stage:") and e.time_range.end > e.time_range.start]
    out: dict[str, dict] = {}
    for stage, start, end in ranges:
        inside = [(max(a, start), min(b, end)) for a, b, _ in kernels if b > start and a < end]
        s = out.setdefault(stage, {"wall_ms": 0.0, "busy_ms": 0.0, "kernels": 0, "calls": 0})
        s["wall_ms"] += (end - start) / 1e3
        s["busy_ms"] += _union_ms(inside)
        s["kernels"] += len(inside)
        s["calls"] += 1
    for s in out.values():
        s["busy_fraction"] = s["busy_ms"] / s["wall_ms"] if s["wall_ms"] else None
        s["mean_kernel_us"] = 1e3 * s["busy_ms"] / s["kernels"] if s["kernels"] else None
    return out


@app.function(gpu="L40S", volumes={"/vol": runs, "/hf": hf_cache}, timeout=3600)
def profile() -> dict:
    import json
    import time

    import torch
    from dots_tts.runtime import DotsTtsRuntime

    _mirror_stages_into_torch_profiler()
    rt = DotsTtsRuntime.from_pretrained(MODEL, precision="bfloat16", optimize=True)
    gpu = torch.cuda.get_device_name(0)

    def run(nfe: int, profile_inference: bool) -> tuple[dict, float]:
        torch.manual_seed(42)
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = rt.generate(text=TEXT, num_steps=nfe, guidance_scale=1.2, profile_inference=profile_inference)
        torch.cuda.synchronize()
        return out, time.perf_counter() - start

    # str(): a TorchVersion in the result can't be unpickled by a local client without torch.
    results: dict = {"gpu": gpu, "text": TEXT, "model": MODEL, "torch": str(torch.__version__), "per_nfe": {}}
    for nfe in NFES:
        for _ in range(2):  # warmup: compile and CUDA graph capture at this NFE
            run(nfe, False)
        plain = [run(nfe, False)[1] for _ in range(RUNS)]
        staged = []
        for _ in range(RUNS):
            out, wall = run(nfe, True)
            staged.append({"wall_s": wall, "audio_s": float(out["audio"].shape[-1]) / int(out["sample_rate"]),
                           "stages": {k: v["seconds"] for k, v in (out.get("profiling") or {}).items()
                                      if v.get("count")}})
        results["per_nfe"][str(nfe)] = {"plain_wall_s": sorted(plain)[RUNS // 2], "profiled": staged}
        print(nfe, json.dumps(results["per_nfe"][str(nfe)]["profiled"][-1]), flush=True)

    trace_dir = Path("/vol/gpu_profile")
    trace_dir.mkdir(parents=True, exist_ok=True)
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        traced_out, traced_wall = run(TRACE_NFE, True)
    prof.export_chrome_trace(str(trace_dir / f"trace_nfe{TRACE_NFE}.json"))
    results["trace"] = {
        "nfe": TRACE_NFE, "wall_s": traced_wall, "busy_by_stage": _busy_by_stage(prof),
        "top_kernels": prof.key_averages().table(sort_by="cuda_time_total", row_limit=25),
    }
    (trace_dir / "results.json").write_text(json.dumps(results, indent=2))
    runs.commit()
    hf_cache.commit()
    return results


@app.local_entrypoint()
def main() -> None:
    import json

    results = profile.remote()
    table = results["trace"].pop("top_kernels")
    print(json.dumps(results, indent=2))
    print(table)
