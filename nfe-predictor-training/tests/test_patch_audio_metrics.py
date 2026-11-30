"""Automatic patch audio metrics on synthetic tones; not experimental results."""
import csv

import numpy as np
import pytest
import soundfile as sf

from experiments.patch_audio_metrics import PATCH_SECONDS, auc, f0_track, main, pair_metrics

# Spurious Accelerate matmul warnings on macOS; outputs are checked finite in the tests.
pytestmark = pytest.mark.filterwarnings("ignore:.*encountered in matmul:RuntimeWarning")

SR = 16000


def tone(f0, seconds, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    f = np.broadcast_to(np.asarray(f0, float), t.shape)
    phase = 2 * np.pi * np.cumsum(f) / sr
    return 0.3 * (np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase))


@pytest.mark.parametrize("hz", [110.0, 180.0, 300.0])
def test_f0_track_finds_the_pitch(hz):
    f0 = f0_track(tone(hz, 0.5), SR)
    voiced = f0[f0 > 0]
    assert len(voiced) > 0.8 * len(f0)
    assert np.median(voiced) == pytest.approx(hz, rel=0.02)
    assert not f0_track(np.zeros(SR // 2), SR).any()


def test_identical_audio_scores_zero():
    x = tone(150.0, 1.5)
    m = pair_metrics(x, x.copy(), SR, patch_index=2)
    for key in ("window_f0_rmse_st", "window_voicing_mismatch", "window_logmel_dist", "rest_logmel_dist"):
        assert m[key] == pytest.approx(0.0, abs=1e-9)
    assert m["duration_ratio"] == 1.0 and m["window_f0_jitter_ratio"] == pytest.approx(1.0)


def test_pitch_change_after_the_patch_is_measured_there_only():
    ref = tone(150.0, 1.5)
    start = int(5 * PATCH_SECONDS * SR)
    f = np.full(len(ref), 150.0)
    f[start:] = 150.0 * 2 ** (2 / 12)  # two semitones up from patch 5 on
    cand = tone(f, 1.5)
    later = pair_metrics(cand, ref, SR, patch_index=5)
    assert later["window_f0_rmse_st"] == pytest.approx(2.0, abs=0.3)
    # From patch 0 the window (patches 0-3) ends before the change.
    assert pair_metrics(cand, ref, SR, patch_index=0)["window_f0_rmse_st"] < 0.2


def test_auc():
    assert auc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0
    assert auc([0.1, 0.2, 0.9, 0.8], [True, True, False, False]) == 0.0
    assert auc([0.5, 0.5], [True, False]) == 0.5
    assert auc([0.5, 0.6], [True, True]) is None


def test_cli_reports_auc(tmp_path, capsys):
    ref = tone(150.0, 1.0)
    rows = []
    for i, (shift, label) in enumerate([(0, "pass"), (0.2, "pass"), (3, "fail"), (4, "fail"), (1, "unknown")]):
        sf.write(tmp_path / f"c{i}.wav", tone(150.0 * 2 ** (shift / 12), 1.0), SR)
        rows.append({"candidate_audio_path": f"c{i}.wav", "reference_audio_path": "ref.wav",
                     "patch_index": 0, "nfe": 4 if label == "fail" else 32, "listening_pass": label})
    sf.write(tmp_path / "ref.wav", ref, SR)
    with (tmp_path / "pairs.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert main(["--pairs", str(tmp_path / "pairs.csv"), "--audio-root", str(tmp_path),
                 "--out", str(tmp_path / "m.csv")]) == 0
    out = capsys.readouterr().out
    assert '"labelled": 4' in out and '"window_f0_rmse_st": 1.0' in out
