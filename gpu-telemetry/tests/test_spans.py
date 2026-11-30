import time

import pytest

from telemetry.spans import STAGES, SpanRecorder


def _run(tel, patches=3, stages=STAGES):
    for i in range(patches):
        with tel.patch(i):
            for st in stages:
                with tel.span(st):
                    time.sleep(0.0005)
            time.sleep(0.0005)  # untimed glue -> unattributed


def test_stage_sums_plus_unattributed_equal_total():
    tel = SpanRecorder(use_cuda=False)
    _run(tel)
    s = tel.finalize()
    stage_sum = sum(v["total_ms"] for v in s["stages"].values())
    assert stage_sum + s["unattributed_ms"] == pytest.approx(s["total_ms"], abs=1e-9)
    assert s["unattributed_ms"] > 0  # the glue sleeps are not folded into a stage
    assert s["patch_count"] == 3
    assert all(v["calls"] == 3 for v in s["stages"].values())
    # Per-patch rows add up to the stage totals.
    for st in STAGES:
        assert sum(r[f"{st}_ms"] for r in s["patches"]) == pytest.approx(s["stages"][st]["total_ms"])
    assert s["timer"] == "perf_counter"
    assert s["memory"]["peak_allocated_mb"] == "n/a"


def test_stage_that_never_ran_is_zero_not_missing():
    tel = SpanRecorder(use_cuda=False)
    _run(tel, patches=2, stages=("generation",))
    s = tel.finalize()
    assert s["stages"]["prediction"]["total_ms"] == 0.0
    assert s["stages"]["prediction"]["calls"] == 0
    assert s["stages"]["prediction"]["mean_ms"] == "n/a"
    assert s["adaptation_overhead_ms"] == 0.0
    assert all(r["prediction_ms"] == 0.0 for r in s["patches"])


@pytest.mark.parametrize("enabled", [True, False])
def test_unknown_stage_name_raises(enabled):
    tel = SpanRecorder(enabled=enabled, use_cuda=False)
    with pytest.raises(ValueError, match="unknown stage 'decode'"):
        tel.span("decode")


def test_nested_spans_raise():
    tel = SpanRecorder(use_cuda=False)
    with tel.patch(0), tel.span("prediction"):
        with pytest.raises(RuntimeError, match="cannot nest"):
            with tel.span("generation"):
                pass


def test_span_outside_patch_and_duplicate_patch_raise():
    tel = SpanRecorder(use_cuda=False)
    with pytest.raises(RuntimeError, match="outside tel.patch"):
        with tel.span("generation"):
            pass
    with tel.patch(0):
        pass
    with pytest.raises(ValueError, match="already recorded"):
        with tel.patch(0):
            pass


def test_disabled_records_nothing():
    tel = SpanRecorder(enabled=False)
    _run(tel)
    assert tel.span_count == 0
    assert tel.finalize() is None
