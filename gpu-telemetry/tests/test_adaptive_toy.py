import pytest

from telemetry.adaptive_toy import AdaptiveToyTTS
from telemetry.spans import SpanRecorder

# Small patches keep the tests fast; structure and determinism don't depend on size.
SMALL = dict(rows=32, dim=64)


def test_same_seed_gives_same_nfe_choices():
    a = AdaptiveToyTTS(**SMALL).generate(12, "adaptive")
    b = AdaptiveToyTTS(**SMALL).generate(12, "adaptive")
    assert a["nfe_per_patch"] == b["nfe_per_patch"]
    assert a["checksum"] == b["checksum"]
    assert len(set(a["nfe_per_patch"])) > 1  # the scheduler actually adapts


def test_adaptive_records_all_four_stages_per_patch():
    r = AdaptiveToyTTS(**SMALL).generate(6, "adaptive")
    s = r["summary"]
    assert r["patch_count"] == s["patch_count"] == 6
    assert all(v["calls"] == 6 for v in s["stages"].values())
    assert r["nfe_sum"] == sum(r["nfe_per_patch"])
    assert set(r["nfe_per_patch"]) <= {4, 8, 16}


def test_fixed_mode_skips_adaptation_stages():
    r = AdaptiveToyTTS(**SMALL).generate(5, "fixed", fixed_nfe=8)
    s = r["summary"]
    assert r["nfe_per_patch"] == [8] * 5
    assert r["budget_switches"] == 0
    assert s["adaptation_overhead_ms"] == 0.0
    for st in ("feature_extraction", "prediction", "budget_switch"):
        assert s["stages"][st]["calls"] == 0
    assert s["stages"]["generation"]["calls"] == 5


def test_disabled_recorder_still_generates():
    r = AdaptiveToyTTS(**SMALL).generate(4, "adaptive", tel=SpanRecorder(enabled=False))
    assert r["summary"] is None
    assert len(r["nfe_per_patch"]) == 4


def test_bad_mode_raises():
    with pytest.raises(ValueError, match="mode must be one of"):
        AdaptiveToyTTS(**SMALL).generate(2, "sometimes")
