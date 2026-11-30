# Mixed per-patch NFE: what switching costs

Run on 2026-11-26: `scripts/mixed_nfe.py`, dots.tts-soar, bf16, one ~7.4 s sentence, seed 42, RTX 5060 Laptop
(8 GB), WSL2. Per-patch DiT time is CUDA-synchronized (`time_patches=True`), which adds a sync per patch.
Raw numbers: `results/mixed_nfe/{eager,optimized}_soar_rtx5060.json`.

## Results

| Schedule | NFE switches | DiT steps | Eager wall | Optimized wall |
|---|---:|---:|---:|---:|
| fixed 32 | 0 | ~1450 | 26.1 s | 17.0 s |
| fixed 16 | 0 | 736 | 14.3 s | 7.5 s |
| fixed 8 | 0 | 376 | 8.8 s | 4.2 s |
| 32, 32, 32, then 8 | 1 | 448 | 8.9 s | 5.6 s |
| blocks: 8×6, 16×6, then 8 | 2 | ~420 | 9.0 s | 5.8 s |
| alternate 8 / 32 every patch | ~46 | ~940 | 20.8 s | **54.5 s** |

All runs produced finite audio. A constant schedule through `generate_scheduled` is bit-identical to
`generate_fixed_nfe` on both paths. Patch counts differ by a few between schedules because a different
NFE changes the generated audio and so where EOS lands.

### Optimized path, DiT time per patch

| Patch | Same NFE as the previous patch | NFE changed |
|---|---:|---:|
| at NFE 8 | ~49 ms | ~420-470 ms |
| at NFE 16 | ~124 ms | ~970 ms |
| at NFE 32 | ~307 ms | ~1900 ms |

## Why

- **Eager:** no DiT KV cache, every step recomputes attention over the whole sequence. A step costs about
  16 ms whatever the schedule, so time follows the number of DiT steps and switching is free.
- **Optimized:** the DiT KV cache keeps one K/V copy per ODE step (`cache_k[i]`). The K/V at step i depends
  on the adaLN modulation for time t_i = i/nfe, so a cache only fits one NFE. On a change, dots.tts
  (`DiTSolver._ensure_cache`) allocates a new cache and `runner.prefill` recomputes K/V for the whole
  history at every ODE step. Correct, but each switch costs about 8× a normal patch. In this short
  utterance it barely grew with position (1890 → 1985 ms at NFE 32 over 46 patches).

## What it means for adaptive NFE

- On the optimized path, a schedule that flips NFE often is **slower than fixed 32** (54.5 s vs 17.0 s).
  Savings come from long runs at a low NFE.
- Break-even on this GPU: dropping 32 → 8 costs ~420 ms once and saves ~258 ms per patch after, so it pays
  off after about 2 patches. Going back up 8 → 32 costs ~1600 ms extra.
- The policy should therefore be switch-aware: for example a minimum run length, hysteresis, or a switch
  penalty in the decision. The model's per-patch probabilities stay the same; only the selection changes.

## Executor ideas to make switching cheap (not built)

- **Nested time grids.** With t_i = i/nfe, the times of NFE 8 are every 4th time of NFE 32
  (i/8 = 4i/32), and NFE 16 is every 2nd. One cache kept at the finest grid (32) could serve 8 and 16 by
  striding, if every patch's K/V were written for all 32 times.
- **Incremental catch-up.** A finished patch's K/V at a given time depends only on that patch and t_i, not
  on the noise. So instead of re-prefilling the whole history, compute only the missing times for the patches
  decoded since the cache was last used. The cost then depends on how many patches were missed, not on the
  utterance length.
- Both mean changing how the optimized path writes and reads the cache (`optimized.py`, and dots.tts's
  `_ensure_cache`). Worth doing only if the trained predictor actually switches often.

## Built: 32-slot cache, always filled (`slot_cache.py`, opt-in)

`Executor(model, slot_cache=True)`. Nested time grids, done as "always fill":

- One cache per request in stock's layout with nfe = 32 (`[32 slots, layers, branch, heads, tokens, dim]`).
- Patch at NFE n decodes on slots `0, 32/n, 2*32/n, ...` with the same per-NFE adaLN table as stock. Each step
  writes the previous patch's K/V at its slot, as stock does.
- Then `fill_slots` computes the previous patch's K/V at the other 32 - n slots in one batched pass, reading
  only the real history (not the padded capacity). NFE 32 has nothing to fill.
- Every patch ends with all 32 slots complete, so the next patch can use any NFE dividing 32 with no rebuild.
- Code checks: flow-matching times are `arange(n)/n`, exactly equal to every (32/n)-th 32-step time in fp32
  and bf16 (tested); a patch's K/V depends only on the history and the time, not on the patch being decoded.
  Not for MeanFlow (its schedule also uses step durations).
- NFE must divide 32. Training's other heads (6, 10, 12, 20, 24) don't land on slots, so they would need the
  rebuild path.

### Correctness

- CPU, tiny random DiT, stock `DiTSolver(optimize=True)` as reference (`tests/test_slot_cache.py`):
  - constant NFE 1/4/8/16/32: bit-identical, fp32 and bf16, growing and fixed cache buckets
  - mixed schedules: match stock's rebuild path to ~1e-5 relative (fp32). A test that disables the fill
    fails by > 0.1, so the comparison catches real mistakes.
- Real model (`scripts/slot_cache_check.py`, soar, bf16, RTX 5060):
  - constant NFE 4/8/16/32: audio bit-identical to `generate_fixed_nfe`
  - mixed: the first patch that can differ is within 0.8-1.2% (relative L2) of the rebuild path's latent,
    i.e. bf16 rounding (the two paths compute history K/V with different kernels: decode steps vs prefill).
    After that the audio diverges (different EOS, correlation 0.5-0.8): each patch feeds the LM, so small
    differences snowball into a different but equally valid sample. Same seed doesn't mean same audio here;
    compare quality with evals, not waveforms.

### Speed (one sentence, seed 42, a game was running on the GPU, so times are noisy but back to back)

| Schedule | Rebuild | Slots | |
|---|---:|---:|---:|
| fixed 32 | 9.5 s | 9.4 s | same (no fill) |
| fixed 16 | 5.2 s | 7.4 s | 0.69x |
| fixed 8 | 2.4 s | 6.1 s | 0.39x |
| fixed 4 | 1.9 s | 5.4 s | 0.35x |
| 32, 32, 32, then 8 | 3.1 s | 6.1 s | 0.51x |
| blocks 8 / 16 | 3.5 s | 6.0 s | 0.59x |
| alternate 8 / 32 | 40.8 s | 7.6 s | **5.3x** |
| alternate 4 / 16 | 18.7 s | 5.7 s | **3.3x** |

Per patch (median): a switch costs ~60-170 ms on slots vs ~160-480 ms rebuilding. But the fill adds ~50-80 ms
to every patch below NFE 32 (NFE 8: 20 → 100 ms; NFE 4: 10 → 88 ms). Peak VRAM ~6.9 GB either way.

The first version passed each slot to the compiled step as a non-contiguous view, which made even NFE 32
~70% slower under CUDA graphs, and filled against the padded capacity; both fixed (stock layout, trimmed
history).

### Where this leaves it

- Off by default; the default (rebuild) path is unchanged and still bit-identical to stock.
- Wins only when the NFE switches often. For steady low NFE the fill costs more than the steps it saves.
- The fill runs eagerly (no torch.compile / CUDA graphs) at a new shape every patch; not profiled yet, but at
  this size it is likely launch overhead more than math. Next: compile it with the history padded to a few buckets, or fill lazily (only when a
  higher NFE needs the slots, design 2). Decide after seeing how often the trained predictor switches.
