"""Real-model check of the 32-slot KV cache (slot_cache.py) against stock's rebuild-on-switch path.

Optimized path only (that's where the KV cache is). For each schedule, runs the same prompt and seed twice:
  rebuild: Executor(model)                  stock behaviour, cache rebuilt whenever the NFE changes
  slots:   Executor(model, slot_cache=True) one 32-slot cache, a fill call per patch below NFE 32

Checks:
  - constant schedules on the slot path are bit-identical to generate_fixed_nfe (no regression)
  - mixed schedules: slot audio vs rebuild audio (same length? correlation, SNR)
  - per-patch DiT time: the fill cost (constant low NFE) and the switch cost (mixed)

    python scripts/slot_cache_check.py --out-dir runs/slot_cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from adaptive_nfe import ListScheduler, generate_fixed_nfe, generate_scheduled
from adaptive_nfe.executor import Executor
from dots_tts.runtime import DotsTtsRuntime

TEXT = ("The scheduler decides how many denoising steps each patch of audio receives, "
        "so easy parts of a sentence can be cheaper than hard ones.")

SCHEDULES = {
    "fixed32": [32],
    "fixed16": [16],
    "fixed8": [8],
    "fixed4": [4],
    "high_then_8": [32, 32, 32, 8],
    "blocks_8_16": [8] * 6 + [16] * 6 + [8],
    "alternate_8_32": [8, 32] * 40,
    "alternate_4_16": [4, 16] * 40,
}


def sha(audio: torch.Tensor) -> str:
    return hashlib.sha256(audio.float().cpu().contiguous().numpy().tobytes()).hexdigest()


def seed_all(s: int) -> None:
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    n = min(len(a), len(b))
    d = a[:n] - b[:n]
    snr = 10 * np.log10(np.sum(a[:n] ** 2) / max(float(np.sum(d ** 2)), 1e-20))
    return {"same_length": len(a) == len(b), "len_a": len(a), "len_b": len(b),
            "corr": round(float(np.corrcoef(a[:n], b[:n])[0, 1]), 6), "snr_db": round(float(snr), 1),
            "max_abs_diff": round(float(np.abs(d).max()), 5)}


class Recording:
    """Wraps an executor and keeps each patch's DiT output latent, to compare paths patch by patch."""

    def __init__(self, ex):
        self.ex, self.latents = ex, []

    def decode_patch(self, **kw):
        out = self.ex.decode_patch(**kw)
        self.latents.append(out.detach().float().cpu())
        return out

    def decode_patch_optimized(self, **kw):
        out = self.ex.decode_patch_optimized(**kw)
        self.latents.append(out.detach().float().cpu())
        return out


def first_divergence(a: list, b: list, nfes: list) -> dict | None:
    """First patch whose latent differs between the two paths. Before it, both saw identical inputs, so its
    relative error is the per-patch error of the slot cache itself, before any snowballing."""
    for i, (x, y) in enumerate(zip(a, b)):
        if not torch.equal(x, y):
            return {"patch": i, "nfe": nfes[i], "prev_nfe": nfes[i - 1] if i else None,
                    "rel_err": round(float((x - y).norm() / y.norm()), 5)}
    return None


def run(rt, ex, sched, kw, seed):
    seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    r = generate_scheduled(rt, ListScheduler(sched), executor=ex, time_patches=True, **kw)
    wall = time.perf_counter() - t
    audio = r.output["audio"]
    switched = [i for i in range(1, r.num_patches) if r.nfe_per_patch[i] != r.nfe_per_patch[i - 1]]
    steady = [i for i in range(1, r.num_patches) if i not in switched]
    by_nfe = {}
    for i in steady:
        by_nfe.setdefault(r.nfe_per_patch[i], []).append(r.patch_ms[i])
    return r, audio, {
        "wall_s": round(wall, 3), "patches": r.num_patches, "switches": r.nfe_switches,
        "dit_ms": round(sum(r.patch_ms), 1),
        "steady_ms_by_nfe": {str(k): round(statistics.median(v), 1) for k, v in sorted(by_nfe.items())},
        "switch_ms_median": round(statistics.median([r.patch_ms[i] for i in switched]), 1) if switched else None,
        "finite": bool(torch.isfinite(audio).all()),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        "audio_sha256": sha(audio),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="dots-studio/dots.tts-soar")
    p.add_argument("--text", default=TEXT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--guidance-scale", type=float, default=1.2)
    p.add_argument("--out-dir", type=Path, default=Path("runs/slot_cache"))
    p.add_argument("--schedules", nargs="+", choices=list(SCHEDULES), default=list(SCHEDULES))
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    rt = DotsTtsRuntime.from_pretrained(a.model, precision="bfloat16", optimize=True)
    executors = {"rebuild": Executor(rt.model), "slots": Executor(rt.model, slot_cache=True)}
    kw = dict(text=a.text, guidance_scale=a.guidance_scale)
    print(f"loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    t0 = time.perf_counter()
    for name, ex in executors.items():
        for nfe in (4, 8, 16, 32):
            seed_all(a.seed)
            generate_fixed_nfe(rt, nfe, executor=ex, text="Warm up.", guidance_scale=a.guidance_scale)
        seed_all(a.seed)
        generate_scheduled(rt, ListScheduler([8, 32, 4, 16]), executor=ex, text="Warm up please.",
                           guidance_scale=a.guidance_scale)
        # Catch-ups with history behind them (compiles the slot path's catch-up once, before timing).
        seed_all(a.seed)
        generate_scheduled(rt, ListScheduler([4] * 6 + [16] + [4] * 4 + [32] + [8] * 3 + [32]), executor=ex,
                           text="Warming up the catch up path with a slightly longer sentence.",
                           guidance_scale=a.guidance_scale)
    print(f"warmup {time.perf_counter() - t0:.1f}s", flush=True)

    # No regression: constant schedules on the slot path == generate_fixed_nfe (stock), bit for bit.
    identical = {}
    for nfe in (32, 16, 8, 4):
        seed_all(a.seed)
        ref = generate_fixed_nfe(rt, nfe, executor=executors["rebuild"], **kw)
        seed_all(a.seed)
        got = generate_scheduled(rt, ListScheduler([nfe]), executor=executors["slots"], **kw)
        identical[nfe] = sha(ref.output["audio"]) == sha(got.output["audio"])
        print(f"constant nfe={nfe:2d}: slot path bit-identical to generate_fixed_nfe: {identical[nfe]}", flush=True)

    rows = []
    for sname in a.schedules:
        sched = SCHEDULES[sname]
        row = {"schedule": sname}
        audio, lat, nfes = {}, {}, {}
        for path, ex in executors.items():
            rec = Recording(ex)
            r, au, stats = run(rt, rec, sched, kw, a.seed)
            lat[path], nfes[path] = rec.latents, r.nfe_per_patch
            audio[path] = au.float().cpu().numpy().reshape(-1)
            sf.write(a.out_dir / f"{sname}_{path}.wav", audio[path], int(r.output["sample_rate"]))
            row[path] = stats
        row["slots_vs_rebuild"] = compare(audio["rebuild"], audio["slots"])
        row["first_divergence"] = first_divergence(lat["slots"], lat["rebuild"], nfes["rebuild"])
        row["speedup"] = round(row["rebuild"]["wall_s"] / row["slots"]["wall_s"], 2)
        rows.append(row)
        rb, sl, cmp_ = row["rebuild"], row["slots"], row["slots_vs_rebuild"]
        print(f"{sname:15s} rebuild {rb['wall_s']:6.2f}s  slots {sl['wall_s']:6.2f}s  x{row['speedup']:<5} "
              f"steady rb={rb['steady_ms_by_nfe']} sl={sl['steady_ms_by_nfe']} "
              f"switch rb={rb['switch_ms_median']} sl={sl['switch_ms_median']} "
              f"vram rb={rb['peak_vram_mb']} sl={sl['peak_vram_mb']}MB | audio same_len={cmp_['same_length']} "
              f"corr={cmp_['corr']} snr={cmp_['snr_db']}dB finite={sl['finite']} first_div={row['first_divergence']}",
              flush=True)

    summary = {"model": a.model, "text": a.text, "seed": a.seed,
               "gpu": torch.cuda.get_device_name(), "constant_bit_identical": identical, "runs": rows}
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {a.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
