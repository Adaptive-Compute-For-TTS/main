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

## Built: 32-slot cache, filled lazily (`slot_cache.py`, opt-in)

`Executor(model, slot_cache=True)`. Nested time grids plus incremental catch-up:

- One cache per request with a slot for each of the 32 step times. Each slot is its own tensor,
  `[layers, branch, heads, tokens, dim]`, exactly what stock's compiled step gets for one ODE step.
- Each slot remembers how far its history is filled (`filled[s]`).
- Patch at NFE n decodes on slots `0, 32/n, 2*32/n, ...` with the same per-NFE adaLN table as stock. Each step
  writes the previous patch's K/V at its slot, as stock does.
- Before decoding, any of those slots that are behind get caught up: K/V for only the missing history tokens,
  all lagging slots in one batched call (`catch_up`, `torch.compile` with dynamic shapes on CUDA, lengths
  padded to 8-patch multiples).
- Staying at one NFE or going down (the 8-grid is inside the 32-grid) never catches up anything. Going up
  catches up only what was skipped.
- Code checks: flow-matching times are `arange(n)/n`, exactly equal to every (32/n)-th 32-step time in fp32
  and bf16 (tested); a patch's K/V depends only on the history and the time, not on the patch being decoded.
  Not for MeanFlow (its schedule also uses step durations).
- NFE must divide 32. Training's other heads (6, 10, 12, 20, 24) don't land on slots, so they would need the
  rebuild path.

### Correctness

- CPU, tiny random DiT, stock `DiTSolver(optimize=True)` as reference (`tests/test_slot_cache.py`, 39 tests):
  - constant NFE 1/4/8/16/32: bit-identical, fp32 and bf16, growing and fixed cache buckets, with and without
    a voice-prompt prefix; never catches up
  - going down never catches up; going up catches up exactly the skipped slots and patches
  - mixed schedules: match stock's rebuild path to ~1e-5 relative (fp32). A test that disables the catch-up
    fails by > 0.1, so the comparison catches real mistakes.
- Real model (`scripts/slot_cache_check.py`, soar, bf16, RTX 5060):
  - constant NFE 4/8/16/32: audio bit-identical to `generate_fixed_nfe`
  - mixed: the first patch that can differ is within 0.8-1.2% (relative L2) of the rebuild path's latent,
    i.e. bf16 rounding (the two paths compute history K/V with different kernels). After that the audio
    diverges (different EOS, correlation 0.5-0.8): each patch feeds the LM, so small differences snowball into
    a different but equally valid sample. Compare quality with evals, not waveforms.

### Speed (one sentence, seed 42, a game was running on the GPU, so times are noisy but back to back)

| Schedule | Rebuild | Slots | |
|---|---:|---:|---:|
| fixed 32 | 9.3 s (173 ms/patch) | 6.6 s (114 ms/patch) | 1.4x |
| fixed 8 | 2.3 s (19.5 ms/patch) | 2.8 s (28.7 ms/patch) | 0.84x |
| fixed 4 | 1.8 s (10.0 ms/patch) | 2.1 s (14.9 ms/patch) | 0.87x |
| 32, 32, 32, then 8 | 3.1 s | 3.0 s | 1.03x |
| blocks 8 / 16 | 3.5 s | 3.0 s | 1.17x |
| alternate 4 / 16 | 18.7 s | 6.4 s | **2.9x** |
| alternate 8 / 32 | 39.1 s | 10.9 s | **3.6x** |

A switch patch costs ~30-160 ms on slots vs ~150-450 ms rebuilding. Raw numbers:
`results/slot_cache/optimized_soar_rtx5060.json`.

How it got here (each version measured on the real model):
1. Always fill all 32 slots after every low-NFE patch, one big `[32, ...]` cache tensor: switching cheap, but
   steady NFE 8 went 20 → 100 ms/patch (uncompiled fill against the padded capacity) and even NFE 32 was ~70%
   slower (slots passed to the compiled step as non-contiguous views).
2. Stock layout + fill trimmed to the real history: NFE 32 back to stock, fill still ~50-80 ms/patch.
3. Lazy fill + compiled catch-up: constant NFE does no catch-up, but steady NFE 8 was still 20 → 45 ms/patch,
   and a shape change mid-request triggered a 9.5 s recompile.
4. One tensor per slot + dynamic-shape compile (current): under CUDA graphs a step's cost seems to follow the
   size of the tensor its slot lives in (stock: ~2.5 ms/step at NFE 8, ~5.4 ms/step at NFE 32). Separate slot
   tensors brought NFE 32 to ~3.6 ms/step, faster than stock. Not profiled, so the cause is a guess.

### Open

- Steady low NFE is still ~5-9 ms/patch slower than stock (~3.6 vs ~2.4 ms/step) with no catch-up running.
  Guess: all 32 slots are allocated up front (stock holds only n). Next: allocate a slot on first use.
- Peak VRAM: a big catch-up (alternate 8 / 32) peaked at 8.2 GB on an 8 GB card, because it gathers every
  lagging slot's history at once. Next: catch up in chunks of slots.
- The NFE-32 speedup from per-slot tensors may also apply to stock's fixed-NFE path; worth checking separately.
- Off by default; the default (rebuild) path is unchanged and still bit-identical to stock.
