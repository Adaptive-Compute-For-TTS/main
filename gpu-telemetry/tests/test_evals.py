import pytest

from telemetry.adaptive_toy import AdaptiveToyTTS
from telemetry.evals import EvalCounter
from telemetry.spans import SpanRecorder

SMALL = dict(rows=32, dim=64)


def _run(model, mode="adaptive", patches=8, **kw):
    tel = SpanRecorder(use_cuda=False)
    with EvalCounter(model.flow_head, tel) as ev:
        r = model.generate(patches, mode, tel=tel, **kw)
    return r, ev


@pytest.mark.parametrize("mode", ["fixed", "adaptive"])
def test_counted_matches_scheduled(mode):
    r, ev = _run(AdaptiveToyTTS(**SMALL), mode)
    e = ev.summary(r["nfe_per_patch"], evals_per_step=1)
    assert e["total_evals"] == e["nfe_sum"] == r["nfe_sum"]
    assert e["evals_match"] is True
    assert [p["evals"] for p in e["per_patch"]] == r["nfe_per_patch"]
    assert e["evals_outside_patch"] == 0


def test_extra_head_call_breaks_match():
    """The case the counter exists to catch: the head runs once more than scheduled."""
    model = AdaptiveToyTTS(**SMALL)
    original = model._generate_patch
    seen = {"n": 0}

    def with_extra_call(x, cache):
        seen["n"] += 1
        if seen["n"] == 3:  # patch 2
            model.flow_head(x, 0.0)
        return original(x, cache)

    model._generate_patch = with_extra_call
    r, ev = _run(model)
    e = ev.summary(r["nfe_per_patch"], evals_per_step=1)
    assert e["total_evals"] == e["nfe_sum"] + 1
    assert e["evals_match"] is False
    assert [p["patch_idx"] for p in e["per_patch"] if not p["match"]] == [2]
    # "auto" must not explain the extra call away.
    assert ev.summary(r["nfe_per_patch"], evals_per_step="auto")["evals_match"] is False


def test_scheduler_nfe_ignored_is_caught():
    """Scheduler reports varying NFE but generation always runs 16 steps."""
    model = AdaptiveToyTTS(**SMALL)
    original = model._generate_patch
    model._generate_patch = lambda x, cache: original(x, model._prepare_cache(16))
    r, ev = _run(model)
    assert len(set(r["nfe_per_patch"])) > 1
    assert ev.summary(r["nfe_per_patch"], evals_per_step=1)["evals_match"] is False
    auto = ev.summary(r["nfe_per_patch"], evals_per_step="auto")
    assert auto["evals_match"] is False and auto["evals_per_step"] == "n/a"


def test_two_calls_per_step_inferred_as_k2():
    """CFG as two head calls per step: auto detects k=2, declared k=1 mismatches."""
    model = AdaptiveToyTTS(**SMALL)
    original = model._generate_patch

    def twice(x, cache):
        original(x, cache)
        return original(x, cache)

    model._generate_patch = twice
    r, ev = _run(model)
    auto = ev.summary(r["nfe_per_patch"], evals_per_step="auto")
    assert auto["evals_per_step"] == 2 and auto["evals_per_step_source"] == "inferred"
    assert auto["evals_match"] is True
    assert ev.summary(r["nfe_per_patch"], evals_per_step=1)["evals_match"] is False
    assert ev.summary(r["nfe_per_patch"], evals_per_step=2)["evals_match"] is True


def test_detach_removes_hook_and_calls_outside_patch_are_counted():
    model = AdaptiveToyTTS(**SMALL)
    tel = SpanRecorder(use_cuda=False)
    x = model._patch_noise(1)[0]
    with EvalCounter(model.flow_head, tel) as ev:
        model.flow_head(x, 0.0)  # no patch open
        with pytest.raises(RuntimeError, match="already attached"):
            ev.attach()
    assert not ev.attached
    assert len(model.flow_head._forward_hooks) == 0
    model.flow_head(x, 0.0)  # after detach: not counted
    assert ev.total == 1 and ev.outside_patch == 1
    assert ev.summary([], evals_per_step=1)["evals_match"] is False


def test_bad_evals_per_step_raises():
    ev = EvalCounter(AdaptiveToyTTS(**SMALL).flow_head)
    with pytest.raises(ValueError, match="evals_per_step"):
        ev.summary([4], evals_per_step=0)
