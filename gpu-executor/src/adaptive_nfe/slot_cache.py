"""Optimized-path DiT decode with one 32-slot KV cache, so a patch can change NFE for free.

The problem (see docs/design/mixed-nfe-kv-cache.md): on the optimized path, dots.tts keeps one K/V copy of
the earlier patches per ODE step, at time t_i = i / nfe. A cache built for one NFE doesn't fit another, so
when a patch's NFE differs from the previous patch's, dots.tts reallocates the cache and recomputes K/V for
the whole history at every ODE step (~8x a normal patch).

The slot cache (design 3): flow-matching times nest. NFE n uses times i / n = (i * 32/n) / 32, so for any n
that divides 32 its times are a subset of the 32-step grid. This keeps one cache with a slot for each of the
32 times, for the whole request:

  1. decode: patch j at NFE n runs its n steps on slots 0, 32/n, 2*32/n, ... Each step reads the history's
     K/V at its slot and writes the previous patch's K/V there (as stock does).
  2. fill: one batched call computes the previous patch's K/V at the other 32 - n slots (real values at
     each slot's time, not copies). NFE 32 has nothing to fill.

Every patch ends with all 32 slots complete for the whole history, so the next patch can run at any NFE
dividing 32 with no rebuild. The cost moves from "~8x a patch per switch" to "one fill call per patch below
NFE 32".

Exactness:
  - A constant schedule matches stock optimize=True bit for bit. Decode steps use the same per-NFE adaLN
    table and write the same slots; filled slots are never read.
  - A mixed schedule matches the rebuild path (decode_patch_optimized) up to float rounding, because filled
    K/V comes from a differently batched computation.

Only for flow matching (soar/base). MeanFlow's schedule also depends on step durations, which differ per
NFE, so its times don't nest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from dots_tts.modules.backbone.dit_inference import DiTKvCache
from dots_tts.modules.backbone.inference_utils import build_causal_update_mask, project_attention

SLOTS = 32
_STATE_ATTR = "_adaptive_nfe_slots"  # our per-request state, kept on dots.tts's DiTSolverState


def slot_indices(nfe: int, slots: int = SLOTS) -> list[int]:
    """The slots NFE `nfe` decodes on: every (slots/nfe)-th one. `nfe` must divide `slots`."""
    nfe = int(nfe)
    if nfe <= 0 or slots % nfe:
        raise ValueError(f"slot KV cache needs an NFE that divides {slots} (e.g. 4, 8, 16, 32), got {nfe}.")
    stride = slots // nfe
    return [i * stride for i in range(nfe)]


@dataclass
class SlotKvCache:
    """K/V for the finished history at every slot.

    Same layout as dots.tts's DiTKvCache with nfe = 32: [slots, layers, branch, heads, capacity_tokens,
    head_dim], contiguous, so each slot `k[s]` is exactly what stock's compiled step expects (a
    non-contiguous slot made every step ~70% slower under CUDA graphs). `dots` wraps the same tensors for
    dots.tts's prefill.
    """

    capacity_patches: int
    capacity_tokens: int
    slots: int
    branch: int
    k: torch.Tensor
    v: torch.Tensor
    dots: DiTKvCache
    valid_tokens: int = 0

    @classmethod
    def allocate(cls, runner, *, branch: int, slots: int = SLOTS) -> SlotKvCache:
        dots = runner.allocate_cache(batch_size=branch // runner.branch_multiplier, nfe=slots)
        return cls(runner.capacity_patches, runner.capacity_tokens, slots, branch, dots.cache_k, dots.cache_v, dots)

    def copy_prefix_from(self, other: SlotKvCache) -> None:
        n = min(other.valid_tokens, self.capacity_tokens)
        if n > 0:
            self.k[..., :n, :].copy_(other.k[..., :n, :])
            self.v[..., :n, :].copy_(other.v[..., :n, :])
        self.valid_tokens = n


@dataclass
class _SlotState:
    cache: SlotKvCache | None = None
    mods: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)  # nfe -> (adaLN [nfe, branch, D], times)
    fills: int = 0  # fill calls this request (for tests / telemetry)


def _slot_state(state) -> _SlotState:
    st = getattr(state, _STATE_ATTR, None)
    if st is None:
        st = _SlotState()
        setattr(state, _STATE_ATTR, st)
    return st


def _mods(st: _SlotState, solver, g_cond: torch.Tensor, nfe: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Same function stock uses (DiTSolver._prepare_schedule), kept per NFE instead of only the last one.
    if nfe not in st.mods:
        mods, schedule = solver._prepare_schedule_flow_matching(g_cond=g_cond, nfe=nfe)
        st.mods[nfe] = (mods, schedule.times)
    return st.mods[nfe]


def _ensure_cache(st: _SlotState, solver, sequence: torch.Tensor):
    runner = solver._get_cached_runner(capacity_patches=solver._resolve_bucket_patches(sequence.size(1)),
                                       device=sequence.device, dtype=sequence.dtype)
    branch = solver.branch_multiplier * int(sequence.size(0))
    cache = st.cache
    if cache is not None and cache.capacity_tokens == runner.capacity_tokens and cache.branch == branch:
        return runner, cache
    new = SlotKvCache.allocate(runner, branch=branch)
    if cache is not None and cache.branch == branch:
        new.copy_prefix_from(cache)  # longer length bucket: keep the history, as stock does
    st.cache = new
    return runner, new


@torch.no_grad()
def fill_slots(runner, cache: SlotKvCache, *, prev_unit: torch.Tensor, cfg_prev_unit: torch.Tensor,
               persistent_len: int, mods_all: torch.Tensor, skip: list[int]) -> None:
    """Compute prev_unit's K/V at every slot in one batched pass, write it to the slots not in `skip`.

    prev_unit's K/V depends only on the history before it and on the slot's time (via the adaLN mods), not on
    the patch being decoded. So it can be computed without the current patch, for all missing slots at once:
    batch row (slot s, branch b) attends to slot s's history. Only the real history (persistent_len tokens) is
    read, not the padded cache capacity. Slots in `skip` were already written by this patch's decode steps
    and are left as they are, which keeps constant-NFE runs bit-identical to stock.
    """
    skip_set = set(skip)
    missing = [s for s in range(cache.slots) if s not in skip_set]
    if not missing:
        return
    dit = runner.context.dit
    unit, branch, m = runner.unit_len, cache.branch, len(missing)
    idx = torch.tensor(missing, device=prev_unit.device, dtype=torch.long)
    x = torch.cat([prev_unit, cfg_prev_unit], dim=0).repeat(m, 1, 1)  # [m*branch, unit, hidden], slot-major
    all_mods = mods_all[idx].reshape(m * branch, -1)
    # History is all valid (trimmed), prev_unit attends causally to itself.
    mask = build_causal_update_mask(capacity_tokens=persistent_len, valid_persistent_tokens=persistent_len,
                                    prev_len=unit, current_len=0, device=x.device)
    cos, sin = runner.rotary_for(start_pos=persistent_len)
    cos, sin = cos[:, :unit], sin[:, :unit]
    hist = slice(0, persistent_len)
    rows = (m * branch, runner.num_heads, persistent_len, runner.head_dim)
    new_k = torch.empty(runner.num_layers, m * branch, runner.num_heads, unit, runner.head_dim,
                        device=x.device, dtype=cache.k.dtype)
    new_v = torch.empty_like(new_k)

    def attention(layer_idx, block, attn_in):
        key_prefix = cache.k[idx, layer_idx, :, :, hist, :].reshape(rows)
        value_prefix = cache.v[idx, layer_idx, :, :, hist, :].reshape(rows)
        out, k, v = project_attention(block.attn, attn_in, num_heads=runner.num_heads, head_dim=runner.head_dim,
                                      rotary_cos=cos, rotary_sin=sin, key_prefix=key_prefix,
                                      value_prefix=value_prefix, attn_mask=mask, dropout_p=0.0)
        new_k[layer_idx].copy_(k)
        new_v[layer_idx].copy_(v)
        return out

    dit.run_modulated_blocks(x=x, all_mods=all_mods, attention=attention)

    dst = slice(persistent_len, persistent_len + unit)
    for cache_t, new_t in ((cache.k, new_k), (cache.v, new_v)):
        # new_t [layers, m*branch, ...] -> [m, layers, branch, ...] to match the cache's slot-first layout.
        n = new_t.view(runner.num_layers, m, branch, runner.num_heads, unit, runner.head_dim).permute(1, 0, 2, 3, 4, 5)
        cache_t[idx, :, :, :, dst, :] = n


@torch.no_grad()
def decode_patch_slots(
    *,
    solver,
    state,
    sequence: torch.Tensor,
    cfg_sequence: torch.Tensor,
    fm_seq_len: int,
    g_cond: torch.Tensor,
    nfe: int,
    guidance_scale: float,
) -> torch.Tensor:
    """decode_patch_optimized with the 32-slot cache: same arguments, same output, any NFE dividing 32."""
    if solver.meanflow or not solver.optimize:
        raise NotImplementedError("decode_patch_slots only supports the flow-matching solver with optimize=True.")
    nfe, fm_seq_len = int(nfe), int(fm_seq_len)
    slot_ids = slot_indices(nfe)
    solver._validate_decode_args(fm_seq_len=fm_seq_len, nfe=nfe, cfg_sequence=cfg_sequence,
                                 guidance_scale=guidance_scale)
    ctx = solver.context
    hidden_patch_size, unit_len = int(ctx.hidden_patch_size), int(ctx.unit_len)
    prefix_len = fm_seq_len - hidden_patch_size
    if prefix_len < 0 or prefix_len % unit_len != 0:
        raise RuntimeError(f"Unexpected FM sequence layout: fm_seq_len={fm_seq_len} prefix_len={prefix_len} "
                           f"unit_len={unit_len}.")

    batch_size = int(sequence.size(0))
    current_hidden = sequence[:, prefix_len : prefix_len + hidden_patch_size]
    cfg_current_hidden = cfg_sequence[:, prefix_len : prefix_len + hidden_patch_size]
    z = torch.randn((batch_size, int(ctx.latent_patch_size), ctx.noise_latent_dim),
                    dtype=sequence.dtype, device=sequence.device)  # same draw as stock
    st = _slot_state(state)
    mods, times = _mods(st, solver, g_cond, nfe)
    guidance = sequence.new_tensor(float(guidance_scale))
    flow_dt = sequence.new_tensor(1.0 / nfe)

    if prefix_len == 0:  # first patch: no history, no cache
        runner = solver._get_cached_runner(capacity_patches=solver._resolve_bucket_patches(fm_seq_len),
                                           device=sequence.device, dtype=sequence.dtype)
        for i in range(nfe):
            vt = runner.current_step(z, current_hidden=current_hidden, all_mods=mods[i], t=times[i],
                                     cfg_current_hidden=cfg_current_hidden, guidance_scale=guidance)
            z = z + flow_dt * vt
        return z

    persistent_len = prefix_len - unit_len
    prev_unit = sequence[:, persistent_len:prefix_len]
    cfg_prev_unit = cfg_sequence[:, persistent_len:prefix_len]
    runner, cache = _ensure_cache(st, solver, sequence[:, :fm_seq_len])
    if cache.valid_tokens != persistent_len:
        # History we haven't seen (e.g. a voice-prompt prefix before the first decoded patch): compute it at
        # all 32 slots once. Never happens because of an NFE change.
        runner.prefill(kv_cache=cache.dots, prefix_sequence=sequence[:, :persistent_len],
                       cfg_prefix_sequence=cfg_sequence[:, :persistent_len], all_mods_by_ode=_mods(st, solver, g_cond, SLOTS)[0])
        cache.valid_tokens = persistent_len
    block_mask, sdpa_mask = runner.masks_for(valid_persistent_tokens=persistent_len)
    rotary_cos, rotary_sin = runner.rotary_for(start_pos=persistent_len)
    dst = slice(persistent_len, prefix_len)
    cache_k, cache_v = cache.dots.cache_k, cache.dots.cache_v

    for i, s in enumerate(slot_ids):
        vt, new_k, new_v = runner.step(
            z, prev_unit=prev_unit, current_hidden=current_hidden, all_mods=mods[i],
            cache_k=cache_k[s], cache_v=cache_v[s], block_mask=block_mask, sdpa_mask=sdpa_mask,
            rotary_cos=rotary_cos, rotary_sin=rotary_sin, t=times[i], cfg_prev_unit=cfg_prev_unit,
            cfg_current_hidden=cfg_current_hidden, guidance_scale=guidance,
        )
        z = z + flow_dt * vt
        cache_k[s, :, :, :, dst, :].copy_(new_k)
        cache_v[s, :, :, :, dst, :].copy_(new_v)

    if nfe < SLOTS:
        fill_slots(runner, cache, prev_unit=prev_unit, cfg_prev_unit=cfg_prev_unit, persistent_len=persistent_len,
                   mods_all=_mods(st, solver, g_cond, SLOTS)[0], skip=slot_ids)
        st.fills += 1
    cache.valid_tokens = prefix_len
    return z
