"""Per-stage span timing for adaptive generation (schema v2 `metrics.adaptation`).

Usage, inside a scheduler's per-patch loop:

    tel = SpanRecorder()
    for i in range(num_patches):
        with tel.patch(i):
            with tel.span("feature_extraction"): ...
            with tel.span("prediction"): ...
            with tel.span("budget_switch"): ...
            with tel.span("generation"): ...
    summary = tel.finalize()

On GPU, span boundaries are CUDA events recorded into the stream; nothing waits
for the GPU until finalize(), which syncs once and resolves every interval. A
stage's time is therefore how long the *stream* took to get from its start
marker to its end marker: CPU-side work that overlaps already-queued GPU work
costs ~0, which is what "does this add latency?" asks. Syncing per span would
remove that overlap and overstate exactly the small overheads being measured.
On CPU, boundaries are perf_counter readings.

Not thread-safe: use one recorder per generation loop.
"""

import time

import torch

from .fingerprint import NOT_AVAILABLE
from .memory import BYTES_PER_MB

STAGES = ("feature_extraction", "prediction", "budget_switch", "generation")
OVERHEAD_STAGES = ("feature_extraction", "prediction", "budget_switch")
_STAGE_SET = frozenset(STAGES)


class _Noop:
    """Shared do-nothing context manager returned by a disabled recorder."""

    __slots__ = ()

    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


_NOOP = _Noop()


class _StageSpan:
    __slots__ = ("_rec", "_stage", "_start")

    def __init__(self, rec, stage):
        self._rec = rec
        self._stage = stage

    def __enter__(self):
        self._start = self._rec._begin_span(self._stage)
        return None

    def __exit__(self, exc_type, exc, tb):
        # Recorded even if the body raised: the time was really spent.
        self._rec._end_span(self._stage, self._start)
        return False


class _PatchScope:
    __slots__ = ("_rec", "_idx")

    def __init__(self, rec, idx):
        self._rec = rec
        self._idx = idx

    def __enter__(self):
        self._rec._begin_patch(self._idx)
        return None

    def __exit__(self, exc_type, exc, tb):
        self._rec._patch = None
        return False


class SpanRecorder:
    """Records stage spans tagged with a patch index; summarize with finalize().

    enabled=False makes span()/patch() near-zero-cost no-ops (stage names are
    still validated) and finalize() returns None.
    use_cuda: None picks CUDA if available; False forces the CPU timer.
    track_memory: per-stage peak memory (CUDA only); False skips the allocator calls.
    """

    def __init__(self, enabled=True, use_cuda=None, track_memory=True):
        if use_cuda is None:
            use_cuda = torch.cuda.is_available()
        elif use_cuda and not torch.cuda.is_available():
            raise ValueError("use_cuda=True but CUDA is not available")
        self.enabled = enabled
        self._cuda = use_cuda
        self._track_memory = track_memory and use_cuda
        # One tuple per span: (stage, patch_idx, start, end, peak_alloc_bytes).
        # start/end are CUDA events or perf_counter seconds; resolved in finalize().
        self._spans = []
        self._patch_order = []
        self._patches_seen = set()
        self._patch = None   # index of the open patch, or None
        self._active = None  # name of the open stage span, or None
        self._run_peak_alloc = 0
        self._run_peak_reserved = 0
        self._finalized = False

    @property
    def timer(self):
        return "cuda_event" if self._cuda else "perf_counter"

    @property
    def span_count(self):
        return len(self._spans)

    @property
    def current_patch(self):
        """Index of the open tel.patch(i), or None (always None when disabled)."""
        return self._patch

    # ---- public API -------------------------------------------------------

    def patch(self, idx):
        """Context manager tagging every span inside it with patch index `idx`."""
        if not self.enabled:
            return _NOOP
        return _PatchScope(self, idx)

    def span(self, stage):
        """Context manager timing one stage; `stage` must be one of STAGES."""
        if stage not in _STAGE_SET:
            raise ValueError(f"unknown stage {stage!r}; expected one of {', '.join(STAGES)}")
        if not self.enabled:
            return _NOOP
        return _StageSpan(self, stage)

    def finalize(self):
        """Resolve all spans once and return the summary dict (None if disabled).

        Keys: total_ms, stages, unattributed_ms, adaptation_overhead_ms,
        adaptation_overhead_pct, patch_count, patches (per-patch rows),
        timer, memory (run-window peaks), telemetry_resolve_ms.
        """
        if not self.enabled:
            return None
        if self._finalized:
            raise RuntimeError("finalize() already called on this recorder")
        if self._active is not None or self._patch is not None:
            raise RuntimeError("finalize() called with a span or patch still open")
        self._finalized = True

        if self._cuda:
            # Wait for the model's queued work (and our events) outside the clock:
            # that wait is generation time, not telemetry cost.
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        summary = self._summarize()
        summary["telemetry_resolve_ms"] = (time.perf_counter() - t0) * 1000.0
        return summary

    # ---- recording (hot path) ---------------------------------------------

    def _now(self):
        if self._cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()  # enqueued on the current stream; returns immediately
            return ev
        return time.perf_counter()

    def _begin_patch(self, idx):
        if self._finalized:
            raise RuntimeError("recorder already finalized")
        if self._patch is not None:
            raise RuntimeError(f"patch({idx}) opened inside patch({self._patch}); patches cannot nest")
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
            raise ValueError(f"patch index must be a non-negative int, got {idx!r}")
        if idx in self._patches_seen:
            raise ValueError(f"patch {idx} already recorded; indices must be unique per run")
        self._patches_seen.add(idx)
        self._patch_order.append(idx)
        self._patch = idx

    def _begin_span(self, stage):
        if self._finalized:
            raise RuntimeError("recorder already finalized")
        if self._patch is None:
            raise RuntimeError(f"span({stage!r}) opened outside tel.patch(i); every span needs a patch")
        if self._active is not None:
            raise RuntimeError(
                f"span({stage!r}) opened inside span({self._active!r}); "
                "stage spans cannot nest (time would be counted twice)"
            )
        self._active = stage
        if self._track_memory:
            # Host-side allocator counters, no GPU sync. Fold in the peak of the gap
            # since the last boundary, then start a fresh window for this span.
            # Done before the start stamp so its cost lands in the gap, not the stage.
            self._fold_run_peak(torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
            torch.cuda.reset_peak_memory_stats()
        return self._now()

    def _end_span(self, stage, start):
        end = self._now()  # stamp first; memory reads below land in the gap
        peak = None
        if self._track_memory:
            peak = torch.cuda.max_memory_allocated()
            self._fold_run_peak(peak, torch.cuda.max_memory_reserved())
        self._spans.append((stage, self._patch, start, end, peak))
        self._active = None

    def _fold_run_peak(self, alloc, reserved):
        if alloc > self._run_peak_alloc:
            self._run_peak_alloc = alloc
        if reserved > self._run_peak_reserved:
            self._run_peak_reserved = reserved

    # ---- resolution (end of run only) ---------------------------------------

    def _elapsed_ms(self, start, end):
        if self._cuda:
            return start.elapsed_time(end)  # ms, both events complete after sync
        return (end - start) * 1000.0

    def _summarize(self):
        spans = self._spans
        durations = [self._elapsed_ms(s[2], s[3]) for s in spans]
        # Spans never overlap and are appended in order, so the window runs from
        # the first span's start to the last span's end.
        total_ms = self._elapsed_ms(spans[0][2], spans[-1][3]) if spans else 0.0

        per_stage = {st: [] for st in STAGES}
        peaks = {st: [] for st in STAGES}
        rows = {
            idx: {"patch_idx": idx, "time_ms": 0.0, **{f"{st}_ms": 0.0 for st in STAGES}, "mem_bytes": None}
            for idx in self._patch_order
        }
        for (stage, patch_idx, _, _, peak), ms in zip(spans, durations):
            per_stage[stage].append(ms)
            row = rows[patch_idx]
            row[f"{stage}_ms"] += ms
            row["time_ms"] += ms
            if peak is not None:
                peaks[stage].append(peak)
                if row["mem_bytes"] is None or peak > row["mem_bytes"]:
                    row["mem_bytes"] = peak

        def pct(ms):
            return 100.0 * ms / total_ms if total_ms > 0 else NOT_AVAILABLE

        stages = {}
        for st in STAGES:
            ds = per_stage[st]
            stage_total = sum(ds)
            stages[st] = {
                "total_ms": stage_total,
                "mean_ms": stage_total / len(ds) if ds else NOT_AVAILABLE,
                "max_ms": max(ds) if ds else NOT_AVAILABLE,
                "calls": len(ds),
                "pct_of_total": pct(stage_total),
                "peak_allocated_mb": max(peaks[st]) / BYTES_PER_MB if peaks[st] else NOT_AVAILABLE,
            }

        patches = []
        for idx in self._patch_order:
            row = rows[idx]
            mem = row.pop("mem_bytes")
            row["mem_mb"] = mem / BYTES_PER_MB if mem is not None else NOT_AVAILABLE
            patches.append(row)

        overhead_ms = sum(stages[st]["total_ms"] for st in OVERHEAD_STAGES)
        return {
            "total_ms": total_ms,
            "stages": stages,
            # Not clamped: a small negative value on GPU is event-timer resolution
            # (~0.5 us per event), and hiding it would hide a real inconsistency.
            "unattributed_ms": total_ms - sum(s["total_ms"] for s in stages.values()),
            "adaptation_overhead_ms": overhead_ms,
            "adaptation_overhead_pct": pct(overhead_ms),
            "patch_count": len(self._patch_order),
            "patches": patches,
            "timer": self.timer,
            "memory": {
                "peak_allocated_mb": self._run_peak_alloc / BYTES_PER_MB if self._track_memory else NOT_AVAILABLE,
                "peak_reserved_mb": self._run_peak_reserved / BYTES_PER_MB if self._track_memory else NOT_AVAILABLE,
            },
        }


def _fmt(v, spec):
    """Format numbers with `spec`; right-align "n/a" to the same width."""
    if isinstance(v, (int, float)):
        return format(v, spec)
    width = spec.lstrip(">").split(".")[0]
    return format(str(v), f">{width}")


if __name__ == "__main__":
    # Fake 5 patches with sleeps; 1 ms of untimed "loop glue" per patch becomes
    # unattributed time. Expected per patch: 2 + 1 + 0.5 + 20 = 23.5 ms in stages.
    SLEEP_S = {"feature_extraction": 0.002, "prediction": 0.001, "budget_switch": 0.0005, "generation": 0.020}
    GLUE_S = 0.001

    tel = SpanRecorder()
    for i in range(5):
        with tel.patch(i):
            for stage in STAGES:
                with tel.span(stage):
                    time.sleep(SLEEP_S[stage])
            time.sleep(GLUE_S)
    s = tel.finalize()

    print(f"timer: {s['timer']}   patches: {s['patch_count']}   spans: {tel.span_count}")
    print(f"{'stage':<20}{'total_ms':>10}{'mean_ms':>10}{'max_ms':>10}{'calls':>7}{'pct':>8}{'peak_mb':>9}")
    for st, v in s["stages"].items():
        print(
            f"{st:<20}{_fmt(v['total_ms'], '10.2f')}{_fmt(v['mean_ms'], '10.2f')}{_fmt(v['max_ms'], '10.2f')}"
            f"{v['calls']:>7}{_fmt(v['pct_of_total'], '8.1f')}{_fmt(v['peak_allocated_mb'], '9.1f')}"
        )
    print(f"\n{'patch':<7}{'time_ms':>9}{'feat':>8}{'pred':>8}{'budget':>8}{'gen':>8}{'mem_mb':>8}")
    for r in s["patches"]:
        print(
            f"{r['patch_idx']:<7}{r['time_ms']:9.2f}{r['feature_extraction_ms']:8.2f}{r['prediction_ms']:8.2f}"
            f"{r['budget_switch_ms']:8.2f}{r['generation_ms']:8.2f}{_fmt(r['mem_mb'], '8.1f')}"
        )
    stage_sum = sum(v["total_ms"] for v in s["stages"].values())
    print(
        f"\ntotal_ms {s['total_ms']:.2f} = stages {stage_sum:.2f} + unattributed {s['unattributed_ms']:.2f}"
        f"\nadaptation_overhead {s['adaptation_overhead_ms']:.2f} ms ({s['adaptation_overhead_pct']:.1f}% of total)"
        f"\nmemory: {s['memory']}"
        f"\ntelemetry_resolve_ms {s['telemetry_resolve_ms']:.3f}"
    )

    off = SpanRecorder(enabled=False)
    with off.patch(0), off.span("generation"):
        time.sleep(0.001)
    print(f"\ndisabled recorder: spans recorded = {off.span_count}, finalize() -> {off.finalize()}")
