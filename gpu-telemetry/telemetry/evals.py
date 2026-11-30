"""Count real model evaluations with a forward hook (schema v2 eval fields).

    with EvalCounter(model.flow_head, tel) as ev:
        result = model.generate(...)
    evals = ev.summary(result["nfe_per_patch"], evals_per_step=1)

The count comes from the module's actual forward() calls, not from config, so
it proves the NFE the scheduler chose is the NFE that ran. Each call is filed
under the SpanRecorder's open patch (tel.current_patch).

The hook does an int increment and reads a tensor's shape (host-side metadata):
no GPU sync, no tensor data touched.
"""

import torch

from .fingerprint import NOT_AVAILABLE


class EvalCounter:
    """Forward-hook counter for one module (e.g. the flow-matching head).

    tel: optional SpanRecorder; with it, calls are attributed per patch.
    Use as a context manager (attach on enter, detach on exit, even on error),
    or call attach()/detach() directly.
    """

    def __init__(self, module, tel=None):
        self.module = module
        self._tel = tel
        self._handle = None
        self.total = 0
        self.outside_patch = 0
        self.per_patch = {}        # patch_idx -> calls
        self.batch_sizes = set()   # leading dim of the first tensor input

    # ---- attach / detach -------------------------------------------------

    def attach(self):
        if self._handle is not None:
            raise RuntimeError("EvalCounter is already attached")
        self._handle = self.module.register_forward_hook(self._hook)
        return self

    def detach(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    @property
    def attached(self):
        return self._handle is not None

    def __enter__(self):
        return self.attach()

    def __exit__(self, exc_type, exc, tb):
        self.detach()
        return False

    # ---- hot path: runs after every forward() of the module ---------------

    def _hook(self, module, args, output):
        self.total += 1
        if args and isinstance(args[0], torch.Tensor) and args[0].dim() > 0:
            self.batch_sizes.add(args[0].shape[0])  # shape is host metadata: no sync
        patch = self._tel.current_patch if self._tel is not None else None
        if patch is None:
            self.outside_patch += 1
        else:
            self.per_patch[patch] = self.per_patch.get(patch, 0) + 1

    # ---- summary -----------------------------------------------------------

    def summary(self, nfe_per_patch, evals_per_step=1):
        """Compare counted calls with the scheduled NFE.

        nfe_per_patch: NFE per patch, in patch-index order (patch i = position i).
        evals_per_step: int (declared, e.g. 2 for CFG as two calls) or "auto":
          infer k only if every patch ran exactly k * its NFE for the same int k.
        evals_match is strict: the total AND every patch must equal NFE * k, and
        no calls may happen outside a patch, so offsetting errors can't cancel.
        """
        nfe_sum = sum(nfe_per_patch)
        has_patches = self._tel is not None
        evals = [self.per_patch.get(i, 0) for i in range(len(nfe_per_patch))]

        if evals_per_step == "auto":
            source = "inferred"
            k = self._infer_k(nfe_per_patch, evals if has_patches else None, nfe_sum)
        elif isinstance(evals_per_step, int) and not isinstance(evals_per_step, bool) and evals_per_step >= 1:
            source = "declared"
            k = evals_per_step
        else:
            raise ValueError(f"evals_per_step must be a positive int or 'auto', got {evals_per_step!r}")

        if k is None:
            match = False
            per_patch_ok = [False] * len(evals)
        else:
            per_patch_ok = [e == n * k for e, n in zip(evals, nfe_per_patch)]
            match = self.total == nfe_sum * k and (not has_patches or (all(per_patch_ok) and self.outside_patch == 0))

        out = {
            "total_evals": self.total,
            "nfe_sum": nfe_sum,
            "evals_per_step": k if k is not None else NOT_AVAILABLE,
            "evals_per_step_source": source,
            "evals_match": match,
            "evals_outside_patch": self.outside_patch if has_patches else NOT_AVAILABLE,
            "eval_batch_sizes": sorted(self.batch_sizes),
        }
        if has_patches:
            out["per_patch"] = [
                {"patch_idx": i, "nfe": n, "evals": e, "match": ok}
                for i, (n, e, ok) in enumerate(zip(nfe_per_patch, evals, per_patch_ok))
            ]
        return out

    def _infer_k(self, nfe_per_patch, evals, nfe_sum):
        if nfe_sum == 0 or self.total % nfe_sum:
            return None
        k = self.total // nfe_sum
        if k < 1:
            return None
        if evals is not None:
            if self.outside_patch or any(e != n * k for e, n in zip(evals, nfe_per_patch)):
                return None
        return k


if __name__ == "__main__":
    from .adaptive_toy import MODES, AdaptiveToyTTS
    from .spans import SpanRecorder

    model = AdaptiveToyTTS()
    print(f"{'mode':<10}{'patches':>8}{'nfe_sum':>9}{'k':>4}{'source':>10}{'expected':>10}{'counted':>9}{'match':>7}{'batch':>8}")
    for mode in MODES:
        for k_arg in (1, "auto"):
            tel = SpanRecorder()
            with EvalCounter(model.flow_head, tel) as ev:
                r = model.generate(24, mode, fixed_nfe=16, tel=tel)
            e = ev.summary(r["nfe_per_patch"], evals_per_step=k_arg)
            print(
                f"{mode:<10}{r['patch_count']:>8}{e['nfe_sum']:>9}{e['evals_per_step']:>4}{e['evals_per_step_source']:>10}"
                f"{e['nfe_sum'] * e['evals_per_step']:>10}{e['total_evals']:>9}"
                f"{str(e['evals_match']):>7}{str(e['eval_batch_sizes']):>8}"
            )
    print(f"hook detached after the run: {not ev.attached}, hooks left on flow_head: {len(model.flow_head._forward_hooks)}")

    # The case the counter exists for: one extra head call in patch 5.
    original = model._generate_patch
    calls = {"n": 0}

    def generate_patch_with_extra_call(x, cache):
        calls["n"] += 1
        if calls["n"] == 6:  # patch 5
            model.flow_head(x, 0.0)
        return original(x, cache)

    model._generate_patch = generate_patch_with_extra_call
    tel = SpanRecorder()
    with EvalCounter(model.flow_head, tel) as ev:
        r = model.generate(24, "adaptive", tel=tel)
    model._generate_patch = original
    e = ev.summary(r["nfe_per_patch"], evals_per_step=1)
    bad = [p for p in e["per_patch"] if not p["match"]]
    print(
        f"\nbroken run (extra head call in patch 5): scheduled {e['nfe_sum']}, counted {e['total_evals']}, "
        f"evals_match={e['evals_match']}, mismatched patches={bad}"
    )
