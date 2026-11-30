"""A patch-structured toy stand-in for adaptive dots.tts, runnable on CPU.

Generates `num_patches` latent patches autoregressively. Per patch, four stages,
each in a SpanRecorder span:

  feature_extraction  statistics of the previous patch's output
  prediction          tiny MLP -> difficulty in [0, 1]
  budget_switch       difficulty -> NFE from `budgets`; rebuild the time grid and
                      trajectory buffer only when NFE changes (cache prep)
  generation          Euler integration: exactly NFE calls to `flow_head`

In "fixed" mode only `generation` runs per patch (the cache is prepared once,
before the loop), so the adaptation stages record 0.

Cost structure, per patch (ROWS x DIM = 256 x 512): generation ~ NFE * ROWS * DIM^2 MACs
(~34M per step); features ~ 16 * DIM (tail rows only);
prediction ~ 300 MACs; cache prep ~ (NFE+1) * ROWS * DIM bytes written, only on a
switch. Generation dominates and scales with NFE; adaptation stages are bound by
per-op dispatch cost, like small launch-bound kernels on a real GPU.
"""

import math

import torch
from torch import nn

from .spans import SpanRecorder
from .toy_model import SEED, get_device

ROWS, DIM = 256, 512       # one latent patch
FEAT_DIM, HIDDEN = 8, 32   # predictor sizes
DEFAULT_BUDGETS = (4, 8, 16)
MODES = ("fixed", "adaptive")


class FlowHead(nn.Module):
    """Velocity field v(x, t). One forward() call is one function evaluation."""

    def __init__(self, dim=DIM):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.time_emb = nn.Parameter(torch.zeros(dim))

    def forward(self, x, t):
        return torch.tanh(self.proj(x) + t * self.time_emb)


class DifficultyPredictor(nn.Module):
    """Features of the previous patch -> difficulty score in [0, 1]."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEAT_DIM, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))

    def forward(self, feats):
        return torch.sigmoid(self.net(feats)).squeeze()


FEATURE_TAIL_ROWS = 16     # context rows the feature extractor looks at


def extract_features(prev):
    """8 summary statistics of the last FEATURE_TAIL_ROWS rows of a patch.

    Only the tail: it is the context the next patch continues from, and a real
    feature extractor reads a small context, not the whole previous output.
    """
    prev = prev[-FEATURE_TAIL_ROWS:]
    energy = prev.pow(2).mean(dim=1)  # per-row energy
    e_std, e_mean = torch.std_mean(energy)
    e_min, e_max = torch.aminmax(energy)
    p_std, p_mean = torch.std_mean(prev)
    return torch.stack([
        e_mean, e_std, e_min, e_max, p_mean, p_std,
        (prev[1:] - prev[:-1]).abs().mean(),  # how much adjacent rows change
        prev.abs().amax(),
    ])


def time_grid(nfe):
    """NFE+1 points from 0 to 1, denser near both ends (cosine spacing)."""
    return [(1.0 - math.cos(math.pi * k / nfe)) / 2.0 for k in range(nfe + 1)]


def difficulty_to_nfe(difficulty, budgets):
    """Split [0, 1] into len(budgets) equal bins; harder -> larger budget."""
    i = min(int(difficulty * len(budgets)), len(budgets) - 1)
    return budgets[i]


class AdaptiveToyTTS(nn.Module):
    def __init__(self, rows=ROWS, dim=DIM, seed=SEED):
        super().__init__()
        self.rows, self.dim, self.seed = rows, dim, seed
        self.flow_head = FlowHead(dim)
        self.predictor = DifficultyPredictor()
        # Seeded init, independent of torch's global RNG, so the same seed gives
        # the same weights on any device.
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in self.parameters():
                fan_in = p.shape[-1] if p.dim() > 1 else dim
                p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(fan_in))
        self.to(get_device())
        self._calibrate_predictor()

    @torch.no_grad()
    def _calibrate_predictor(self, n_ref=32, spread=2.0):
        """Rescale the predictor's last layer so difficulty spans [0, 1].

        A random-weight MLP squeezes its logits into a narrow band, so every patch
        would get the same budget. Generate a reference chain of patches (its own
        seed, same noise distribution and conditioning as `generate`), run the
        predictor on their features, then shift/scale the final layer so those
        logits have mean 0 and std `spread`: sigmoid then spreads them across all
        bins, as a trained predictor's output would. Done once, at construction.
        """
        ref_noise = self._patch_noise(n_ref, seed=self.seed + 2)
        cache = self._prepare_cache(DEFAULT_BUDGETS[len(DEFAULT_BUDGETS) // 2])
        prev = torch.zeros(self.rows, self.dim, device=get_device())
        feats = []
        for i in range(n_ref):
            prev = self._generate_patch(ref_noise[i] + 0.5 * prev, cache)
            feats.append(extract_features(prev))
        feats = torch.stack(feats)
        last = self.predictor.net[-1]
        logits = self.predictor.net(feats).squeeze(1)
        k = spread / logits.std()
        last.weight.mul_(k)
        last.bias.copy_((last.bias - logits.mean()) * k)

    def _patch_noise(self, num_patches, seed=None):
        """All patch noise drawn up front (outside every span), identical across modes.

        Each patch gets its own scale, so some patches are "harder" (larger
        variance) than others and the predictor has something to react to.
        """
        gen = torch.Generator().manual_seed(self.seed + 1 if seed is None else seed)
        scales = torch.empty(num_patches).uniform_(0.2, 2.0, generator=gen)
        noise = torch.randn(num_patches, self.rows, self.dim, generator=gen)
        return (noise * scales[:, None, None]).to(get_device())

    def _prepare_cache(self, nfe):
        grid = time_grid(nfe)
        # Trajectory buffer, written by generation: the stand-in for a KV/sampler
        # cache whose size depends on the budget.
        traj = torch.empty(nfe + 1, self.rows, self.dim, device=get_device())
        return nfe, grid, traj

    def _generate_patch(self, x, cache):
        nfe, grid, traj = cache
        traj[0] = x
        for k in range(nfe):
            t, dt = grid[k], grid[k + 1] - grid[k]
            x = x + dt * self.flow_head(x, t)
            traj[k + 1] = x
        return x

    @torch.inference_mode()
    def generate(self, num_patches=24, mode="adaptive", fixed_nfe=16, budgets=DEFAULT_BUDGETS, tel=None):
        """Generate `num_patches` patches; returns per-patch NFE and the span summary.

        `tel`: a SpanRecorder to record into (e.g. a disabled one for overhead
        runs); a fresh one is made if None. finalize() is called here.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if num_patches < 1:
            raise ValueError(f"num_patches must be >= 1, got {num_patches}")
        budgets = tuple(budgets)
        tel = tel if tel is not None else SpanRecorder()

        noise = self._patch_noise(num_patches)
        prev = torch.zeros(self.rows, self.dim, device=get_device())
        cache = self._prepare_cache(fixed_nfe) if mode == "fixed" else None
        nfe_per_patch, switches = [], 0

        for i in range(num_patches):
            with tel.patch(i):
                if mode == "adaptive":
                    with tel.span("feature_extraction"):
                        feats = extract_features(prev)
                    with tel.span("prediction"):
                        difficulty = self.predictor(feats)
                    with tel.span("budget_switch"):
                        # .item() is where the scheduler's decision reaches Python;
                        # on GPU it waits for the queued work: a real adaptation cost.
                        nfe = difficulty_to_nfe(difficulty.item(), budgets)
                        if cache is None or cache[0] != nfe:
                            cache = self._prepare_cache(nfe)
                            switches += 1
                with tel.span("generation"):
                    # Condition on the previous patch, as autoregressive TTS does.
                    prev = self._generate_patch(noise[i] + 0.5 * prev, cache)
                nfe_per_patch.append(cache[0])

        checksum = prev.sum().item()  # also waits for queued GPU work
        return {
            "mode": mode,
            "nfe_per_patch": nfe_per_patch,
            "patch_count": num_patches,
            "nfe_sum": sum(nfe_per_patch),
            "budget_switches": switches,
            "checksum": checksum,
            "summary": tel.finalize(),
        }


if __name__ == "__main__":
    PATCHES, FIXED_NFE = 24, 16
    model = AdaptiveToyTTS()
    print(f"device: {get_device()}   patch: {ROWS}x{DIM}   budgets: {DEFAULT_BUDGETS}   fixed NFE: {FIXED_NFE}")

    REPEATS = 5
    for mode in MODES:
        model.generate(PATCHES, mode, FIXED_NFE)  # warmup: thread pools, allocator
    # Alternate modes so laptop clock/thermal drift hits both equally; keep the
    # run with the median total per mode.
    runs = {m: [] for m in MODES}
    for _ in range(REPEATS):
        for mode in MODES:
            runs[mode].append(model.generate(PATCHES, mode, FIXED_NFE))
    results = {m: sorted(rs, key=lambda r: r["summary"]["total_ms"])[REPEATS // 2] for m, rs in runs.items()}
    print(f"(median-total run of {REPEATS} per mode, modes alternated)")

    def row(label, fn):
        print(f"{label:<26}" + "".join(f"{fn(results[m]):>16}" for m in MODES))

    print(f"\n{'':<26}" + "".join(f"{m:>16}" for m in MODES))
    row("patch count", lambda r: r["patch_count"])
    row("NFE sum (scheduled)", lambda r: r["nfe_sum"])
    row("budget switches", lambda r: r["budget_switches"])
    row("total ms", lambda r: f"{r['summary']['total_ms']:.2f}")
    row("generation ms", lambda r: f"{r['summary']['stages']['generation']['total_ms']:.2f}")
    row("generation ms / NFE", lambda r: f"{r['summary']['stages']['generation']['total_ms'] / r['nfe_sum']:.3f}")
    row("adaptation overhead ms", lambda r: f"{r['summary']['adaptation_overhead_ms']:.2f}")
    row("adaptation overhead %", lambda r: f"{r['summary']['adaptation_overhead_pct']:.2f}")
    row("unattributed ms", lambda r: f"{r['summary']['unattributed_ms']:.2f}")
    for st in ("feature_extraction", "prediction", "budget_switch"):
        row(f"  {st} ms", lambda r, st=st: f"{r['summary']['stages'][st]['total_ms']:.3f}")

    for mode in MODES:
        print(f"\nNFE per patch ({mode}): {results[mode]['nfe_per_patch']}")

    fixed_ms = results["fixed"]["summary"]["total_ms"]
    adaptive_ms = results["adaptive"]["summary"]["total_ms"]
    print(f"\nadaptive vs fixed: {adaptive_ms:.2f} / {fixed_ms:.2f} ms = {adaptive_ms / fixed_ms:.2f}x")
