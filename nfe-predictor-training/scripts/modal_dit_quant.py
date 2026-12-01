"""Does 8-bit DiT weights speed up dots.tts, and what does it cost in quality? (Modal, L40S)

The DiT step moves its 689 MB of bf16 weights at ~55% of L40S bandwidth (modal_gpu_profile.py), so
fewer bytes per weight should mean faster steps. Each variant runs in its own container on the stock
optimized path (bf16, torch.compile reduce-overhead), with the DiT blocks' Linear weights quantized by
torchao before the first compile:

  bf16     baseline
  int8wo   int8 weight-only
  fp8wo    float8 weight-only
  fp8dq    float8 dynamic activation + float8 weight (native fp8 GEMM on Ada)

Measured per NFE: DiT (FM) seconds per ODE step from dots.tts's profiler, wall time, and quality:
the first patch's DiT output vs bf16 at the same seed (no history yet, so the difference is the
quantization alone) and faster-whisper WER on each clip. Audio goes to /vol/dit_quant/<variant>/.

    MODAL_PROFILE=... modal run nfe-predictor-training/scripts/modal_dit_quant.py
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

REMOTE = "/root/repo"
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path(REMOTE)
MODEL = "dots-studio/dots.tts-soar"
DOTS_REVISION = "3cb6f94a571097b500038f1619959075282c5c98"
PROMPT_IDS = ("p001", "p004", "p010", "p021", "p038", "p049")
PROMPTS = "quality-evals/wer_cer/prompts/benchmark_prompts_v1.json"
NFES = (4, 8, 32)
VARIANTS = ("bf16", "int8wo", "fp8wo", "fp8dq")
SEED = 42
IGNORE = [".venv", "**/.venv", "**/__pycache__", "runs", "**/*.egg-info", ".pytest_cache"]

# Same layers as modal_patch_pilot.py (cached), plus torchao last.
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
    .pip_install("torchao==0.13.0")
    .add_local_file(REPO / PROMPTS, f"{REMOTE}/{PROMPTS}")
)

app = modal.App("nfe-dit-quant", image=image)
runs = modal.Volume.from_name("nfe-patch-pilot", create_if_missing=True)
hf_cache = modal.Volume.from_name("nfe-patch-pilot-hf", create_if_missing=True)


def _quantize_dit(core, variant: str) -> dict:
    """Quantize the DiT blocks' Linear layers in place, on the fused module the solver will use."""
    import torch
    from dots_tts.modules.backbone.dit_inference import fuse_dit_for_inference
    from torchao.quantization import (Float8DynamicActivationFloat8WeightConfig, Float8WeightOnlyConfig,
                                      Int8WeightOnlyConfig, quantize_)

    dit = fuse_dit_for_inference(core)  # idempotent; the solver reuses this module

    def in_blocks(module, fqn: str) -> bool:
        return isinstance(module, torch.nn.Linear) and "blocks" in fqn.split(".")

    linears = [(n, m) for n, m in dit.named_modules() if in_blocks(m, n)]
    before = sum(m.weight.numel() * m.weight.element_size() for _, m in linears)
    if variant != "bf16":
        config = {"int8wo": Int8WeightOnlyConfig(), "fp8wo": Float8WeightOnlyConfig(),
                  "fp8dq": Float8DynamicActivationFloat8WeightConfig()}[variant]
        quantize_(dit, config, filter_fn=in_blocks)
    return {"quantized_linears": len(linears), "bf16_weight_bytes": before}


@app.function(gpu="L40S", volumes={"/vol": runs, "/hf": hf_cache}, timeout=3600)
def measure(variant: str) -> str:
    import statistics
    import time

    import soundfile as sf
    import torch
    from dots_tts.modules.backbone.dit_inference import DiTSolver
    from dots_tts.runtime import DotsTtsRuntime
    from faster_whisper import WhisperModel

    prompts = {p["id"]: p["text"] for p in json.loads(Path(f"{REMOTE}/{PROMPTS}").read_text())}
    rt = DotsTtsRuntime.from_pretrained(MODEL, precision="bfloat16", optimize=True)
    info = _quantize_dit(rt.model.core, variant)

    first_patches: list[torch.Tensor] = []
    original = DiTSolver.decode_next

    def recording(self, *args, **kwargs):
        z = original(self, *args, **kwargs)
        first_patches.append(z.detach().float().cpu())
        return z

    DiTSolver.decode_next = recording
    asr = WhisperModel("small", device="cpu", compute_type="int8")
    out_dir = Path(f"/vol/dit_quant/{variant}")
    out_dir.mkdir(parents=True, exist_ok=True)

    def generate(text: str, nfe: int):
        first_patches.clear()
        torch.manual_seed(SEED)
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = rt.generate(text=text, num_steps=nfe, guidance_scale=1.2, profile_inference=True)
        torch.cuda.synchronize()
        return out, time.perf_counter() - start, first_patches[0].clone() if first_patches else None

    result: dict = {"variant": variant, **info, "per_nfe": {}}
    for nfe in NFES:
        for _ in range(2):
            generate(prompts[PROMPT_IDS[0]], nfe)  # warmup: compile + CUDA graphs at this NFE
        clips = []
        for pid in PROMPT_IDS:
            out, wall, z0 = generate(prompts[pid], nfe)
            fm = out["profiling"]["FM"]
            audio = out["audio"].float().cpu().numpy().reshape(-1)
            path = out_dir / f"{pid}_nfe{nfe}.wav"
            sf.write(path, audio, int(out["sample_rate"]))
            segments, _ = asr.transcribe(str(path), language="en", beam_size=1)
            clips.append({"prompt_id": pid, "wall_s": wall, "fm_s": fm["seconds"], "fm_calls": fm["count"],
                          "audio_s": len(audio) / int(out["sample_rate"]),
                          "transcript": " ".join(s.text.strip() for s in segments),
                          "first_patch": z0.reshape(-1).tolist() if z0 is not None else None})
        steps = sum(c["fm_calls"] for c in clips) * nfe
        result["per_nfe"][str(nfe)] = {
            "ms_per_dit_step": 1e3 * sum(c["fm_s"] for c in clips) / steps,
            "median_wall_s": statistics.median(c["wall_s"] for c in clips), "clips": clips}
        print(variant, nfe, round(result["per_nfe"][str(nfe)]["ms_per_dit_step"], 3), flush=True)
    DiTSolver.decode_next = original
    runs.commit()
    hf_cache.commit()
    return json.dumps(result)


def _wer(ref: str, hyp: str) -> float:
    norm = lambda s: "".join(c.lower() if c.isalnum() or c.isspace() else " " for c in s).split()  # noqa: E731
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))


@app.local_entrypoint()
def main() -> None:
    import math

    prompts = {p["id"]: p["text"] for p in json.loads((REPO / PROMPTS).read_text())}
    results = {r["variant"]: r for r in map(json.loads, measure.map(VARIANTS))}
    base = results["bf16"]
    summary = {}
    for variant, r in results.items():
        rows = {}
        for nfe, v in r["per_nfe"].items():
            errs = []
            for c, b in zip(v["clips"], base["per_nfe"][nfe]["clips"]):
                if c["first_patch"] and b["first_patch"]:
                    num = math.sqrt(sum((x - y) ** 2 for x, y in zip(c["first_patch"], b["first_patch"])))
                    den = math.sqrt(sum(y * y for y in b["first_patch"]))
                    errs.append(num / den)
            rows[nfe] = {
                "ms_per_dit_step": round(v["ms_per_dit_step"], 3),
                "speedup_vs_bf16": round(base["per_nfe"][nfe]["ms_per_dit_step"] / v["ms_per_dit_step"], 2),
                "median_wall_s": round(v["median_wall_s"], 3),
                "first_patch_rel_err_mean": round(sum(errs) / len(errs), 4) if errs else None,
                "mean_wer": round(sum(_wer(prompts[c["prompt_id"]], c["transcript"]) for c in v["clips"])
                                  / len(v["clips"]), 4),
            }
        summary[variant] = {"quantized_linears": r["quantized_linears"],
                            "bf16_weight_mb": round(r["bf16_weight_bytes"] / 1e6, 1), "per_nfe": rows}
    print("SUMMARY", json.dumps(summary, indent=2))
