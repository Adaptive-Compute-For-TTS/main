"""Optimized-path DiT decode with one 32-slot KV cache, so a patch can change NFE without a rebuild.

The problem (see docs/design/mixed-nfe-kv-cache.md): on the optimized path, dots.tts keeps one K/V copy of
the earlier patches per ODE step, at time t_i = i / nfe. A cache built for one NFE doesn't fit another, so
when a patch's NFE differs from the previous patch's, dots.tts reallocates the cache and recomputes K/V for
the whole history at every ODE step (~8x a normal patch).

The slot cache: flow-matching times nest. NFE n uses times i / n = (i * 32/n) / 32, so for any n that divides
32 its times are a subset of the 32-step grid. This keeps one cache with a slot for each of the 32 times, for
the whole request, and fills slots lazily:

  - Each slot remembers how far its history is filled (`filled[s]`, in tokens).
  - Patch j at NFE n decodes on slots 0, 32/n, 2*32/n, ... Before decoding, any of those slots that are
    behind are caught up: K/V for just the missing history tokens, all lagging slots in one batched call
    (`catch_up`, compiled on CUDA). Then each decode step reads its slot and writes the previous patch's K/V
    there, as stock does.
  - Staying at one NFE or going down (32 -> 8: the 8-grid is inside the 32-grid) never catches up anything,
    so it costs the same as stock. Going up catches up only the slots and patches that were skipped.

Exactness:
  - A constant schedule matches stock optimize=True bit for bit: same per-NFE adaLN table, same slots
    written, no catch-up (a voice-prompt prefix uses stock's prefill on the NFE's own slots).
  - A mixed schedule matches the rebuild path (decode_patch_optimized) up to float rounding, because
    caught-up K/V comes from a differently batched computation.

Only for flow matching (soar/base). MeanFlow's schedule also depends on step durations, which differ per
NFE, so its times don't nest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from dots_tts.modules.backbone.dit_inference import DiTKvCache
from dots_tts.modules.backbone.inference_utils import build_rotary_cos_sin, project_attention

SLOTS = 32
PAD_PATCHES = 8  # catch-up pads history and chunk lengths to multiples of this, so compiled shapes repeat
_STATE_ATTR = "_adaptive_nfe_slots"  # our per-request state, kept on dots.tts's DiTSolverState


def slot_indices(nfe: int, slots: int = SLOTS) -> list[int]:
    """The slots NFE `nfe` decodes on: every (slots/nfe)-th one. `nfe` must divide `slots`."""
    nfe = int(nfe)
    if nfe <= 0 or slots % nfe:
        raise ValueError(f"slot KV cache needs an NFE that divides {slots} (e.g. 4, 8, 16, 32), got {nfe}.")
    stride = slots // nfe
    return [i * stride for i in range(nfe)]


class _SlotList:
    """A list of per-slot tensors that indexes like stock's [nfe, ...] cache tensor (for its prefill)."""

    def __init__(self, items: list[torch.Tensor]):
        self.items = items

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            return self.items[key]
        return self.items[key[0]][key[1:]]


@dataclass
class SlotKvCache:
    """K/V for the finished history at every slot, plus how far each slot is filled.

    One tensor per slot, each [layers, branch, heads, capacity_tokens, head_dim], i.e. exactly what stock's
    compiled step gets for one ODE step. Separate tensors, not one [32, ...] tensor: under CUDA graphs a
    step's cost grew with the size of the tensor its slot lives in (stock: ~2.5 ms/step at NFE 8 vs ~5.4 at
    NFE 32; one 32-slot tensor made every NFE pay the NFE-32 price). Also not a non-contiguous view, which
    made every step ~70% slower.
    """

    capacity_patches: int
    capacity_tokens: int
    slots: int
    branch: int
    k: list[torch.Tensor]
    v: list[torch.Tensor]
    filled: list[int]

    @classmethod
    def allocate(cls, runner, *, branch: int, slots: int = SLOTS) -> SlotKvCache:
        shape = (runner.num_layers, branch, runner.num_heads, runner.capacity_tokens, runner.head_dim)

        def make():
            return [torch.zeros(shape, device=runner.device, dtype=runner.dtype) for _ in range(slots)]

        return cls(runner.capacity_patches, runner.capacity_tokens, slots, branch, make(), make(), [0] * slots)

    def copy_prefix_from(self, other: SlotKvCache) -> None:
        for s in range(self.slots):
            n = min(other.filled[s], self.capacity_tokens)
            if n > 0:
                self.k[s][..., :n, :].copy_(other.k[s][..., :n, :])
                self.v[s][..., :n, :].copy_(other.v[s][..., :n, :])
        self.filled = [min(f, self.capacity_tokens) for f in other.filled]

    def dots_view(self, stride: int) -> DiTKvCache:
        """Slots 0, stride, 2*stride, ... as a stock DiTKvCache (writes land in this cache)."""
        return DiTKvCache(capacity_patches=self.capacity_patches, capacity_tokens=self.capacity_tokens,
                          nfe=self.slots // stride, cache_k=_SlotList(self.k[::stride]),
                          cache_v=_SlotList(self.v[::stride]))


@dataclass
class _SlotState:
    cache: SlotKvCache | None = None
    mods: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)  # nfe -> (adaLN, times)
    catchups: int = 0  # catch-up calls this request (tests / telemetry)
    caught_up_tokens: int = 0  # slot-tokens recomputed by catch-ups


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


# ---- catch-up: K/V for history tokens [start, end) at some slots, one batched pass -------------------- #

def _catch_up_core(dit, x, all_mods, prefix_k, prefix_v, mask, cos, sin, num_heads: int, head_dim: int):
    """x [rows, chunk_pad, hidden] for rows = (slot, branch) pairs. prefix_k/v [layers, rows, heads, P, dim]:
    each row's cached history (padded, masked to the valid part). Rows attend to their history and causally
    to their chunk. Returns K/V [layers, rows, heads, chunk_pad, head_dim]."""
    new_k, new_v = [], []

    def attention(layer_idx, block, attn_in):
        out, k, v = project_attention(block.attn, attn_in, num_heads=num_heads, head_dim=head_dim,
                                      rotary_cos=cos, rotary_sin=sin, key_prefix=prefix_k[layer_idx],
                                      value_prefix=prefix_v[layer_idx], attn_mask=mask, dropout_p=0.0)
        new_k.append(k)
        new_v.append(v)
        return out

    dit.run_modulated_blocks(x=x, all_mods=all_mods, attention=attention)
    return torch.stack(new_k), torch.stack(new_v)


_compiled_core = None


def _core_fn(device: torch.device):
    """Compiled catch-up on CUDA (inductor, dynamic shapes, no CUDA graphs): one compile covers every slot
    count and length, instead of recompiling mid-request when a shape changes (seen: a 9.5 s stall). Eager
    elsewhere."""
    global _compiled_core
    if device.type != "cuda":
        return _catch_up_core
    if _compiled_core is None:
        _compiled_core = torch.compile(_catch_up_core, dynamic=True, fullgraph=False)
    return _compiled_core


def _round_up(n: int, m: int) -> int:
    return -(-n // m) * m


@torch.no_grad()
def catch_up(runner, cache: SlotKvCache, slots: list[int], *, start: int, end: int, sequence: torch.Tensor,
             cfg_sequence: torch.Tensor, mods_32: torch.Tensor) -> None:
    """Fill history tokens [start, end) at `slots` (each already filled up to `start`), in one pass.

    Lengths are padded to PAD_PATCHES patches so the compiled kernel sees few distinct shapes; padded keys
    are masked out and padded query rows are thrown away.
    """
    if end <= start or not slots:
        return
    unit, branch, m = runner.unit_len, cache.branch, len(slots)
    pad = PAD_PATCHES * unit
    chunk = end - start
    chunk_pad = _round_up(chunk, pad)
    prefix_pad = min(_round_up(start, pad), cache.capacity_tokens)
    device = sequence.device
    idx = torch.tensor(slots, device=device, dtype=torch.long)
    rows = m * branch

    def gather(cache_list):  # [layers, rows, heads, prefix_pad, dim], slot-major rows
        p = torch.stack([cache_list[s][:, :, :, :prefix_pad, :] for s in slots], dim=1)
        return p.reshape(runner.num_layers, rows, runner.num_heads, prefix_pad, runner.head_dim)

    x_slot = torch.cat([sequence[:, start:end], cfg_sequence[:, start:end]], dim=0)  # [branch, chunk, hidden]
    if chunk_pad > chunk:
        x_slot = torch.nn.functional.pad(x_slot, (0, 0, 0, chunk_pad - chunk))
    x = x_slot.repeat(m, 1, 1)
    all_mods = mods_32[idx].reshape(m * branch, -1)

    # Keys: [prefix_pad cached | chunk_pad new]. Valid: cached keys < start, and new keys causal (<= query).
    # Padded query rows also see their own key, so every row has at least one key (no NaN).
    q = torch.arange(chunk_pad, device=device).view(-1, 1)
    kv = torch.arange(prefix_pad + chunk_pad, device=device).view(1, -1)
    rel = kv - prefix_pad
    mask = ((kv < start) | ((rel >= 0) & (rel <= q))).view(1, 1, chunk_pad, prefix_pad + chunk_pad)
    cos, sin = build_rotary_cos_sin(runner.context.dit.blocks[0].attn.rotary, start_pos=start, seq_len=chunk_pad,
                                    device=device, batched=True)
    new_k, new_v = _core_fn(device)(runner.context.dit, x, all_mods, gather(cache.k), gather(cache.v), mask,
                                    cos, sin, runner.num_heads, runner.head_dim)
    dst = slice(start, end)
    for cache_list, new_t in ((cache.k, new_k), (cache.v, new_v)):
        n = new_t.view(runner.num_layers, m, branch, runner.num_heads, chunk_pad, runner.head_dim)
        for j, s in enumerate(slots):
            cache_list[s][:, :, :, dst, :].copy_(n[:, j, :, :, :chunk, :])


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

    # Catch up the slots this NFE reads that are behind, grouped by how far they got.
    lagging: dict[int, list[int]] = {}
    for s in slot_ids:
        if cache.filled[s] < persistent_len:
            lagging.setdefault(cache.filled[s], []).append(s)
    for start, group in sorted(lagging.items()):
        if start == 0 and group == slot_ids:
            # Fresh cache with history already present (voice prompt): stock's prefill on this NFE's slots, with
            # its adaLN table, so constant-NFE runs stay bit-identical to stock.
            runner.prefill(kv_cache=cache.dots_view(SLOTS // nfe), prefix_sequence=sequence[:, :persistent_len],
                           cfg_prefix_sequence=cfg_sequence[:, :persistent_len], all_mods_by_ode=mods)
        else:
            catch_up(runner, cache, group, start=start, end=persistent_len, sequence=sequence,
                     cfg_sequence=cfg_sequence, mods_32=_mods(st, solver, g_cond, SLOTS)[0])
            st.catchups += 1
            st.caught_up_tokens += len(group) * (persistent_len - start)
        for s in group:
            cache.filled[s] = persistent_len

    block_mask, sdpa_mask = runner.masks_for(valid_persistent_tokens=persistent_len)
    rotary_cos, rotary_sin = runner.rotary_for(start_pos=persistent_len)
    dst = slice(persistent_len, prefix_len)
    for i, s in enumerate(slot_ids):
        vt, new_k, new_v = runner.step(
            z, prev_unit=prev_unit, current_hidden=current_hidden, all_mods=mods[i],
            cache_k=cache.k[s], cache_v=cache.v[s], block_mask=block_mask, sdpa_mask=sdpa_mask,
            rotary_cos=rotary_cos, rotary_sin=rotary_sin, t=times[i], cfg_prev_unit=cfg_prev_unit,
            cfg_current_hidden=cfg_current_hidden, guidance_scale=guidance,
        )
        z = z + flow_dt * vt
        cache.k[s][:, :, :, dst, :].copy_(new_k)
        cache.v[s][:, :, :, dst, :].copy_(new_v)
        cache.filled[s] = prefix_len
    return z
