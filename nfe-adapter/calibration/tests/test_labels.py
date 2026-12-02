import csv

import pytest

from nfe_calibration.labels import LabelRule, load_clips, make_labels

COLS = ["run_id", "prompt_id", "category", "nfe", "seed", "sim_ref", "wer", "error"]


def _clips(tmp_path, rows):
    p = tmp_path / "clips.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    return p


def test_relative_rule(tmp_path):
    path = _clips(tmp_path, [
        ["xvector_4090", "p1", "short", 4, 42, 0.90, 0.10, ""],   # SIM drop 0.03 > 0.02 -> fail
        ["xvector_4090", "p1", "short", 8, 42, 0.92, 0.05, ""],   # WER +0.05, SIM -0.01 -> pass (edges)
        ["xvector_4090", "p1", "short", 32, 42, 0.93, 0.00, ""],
        ["xvector_4090", "p2", "long", 4, 42, 0.9, 0.0, ""],      # dropped: long bucket
        ["orig_3090", "p1", "short", 4, 42, 0.9, 0.0, ""],        # dropped: other run
    ])
    labels = make_labels(load_clips(path), LabelRule(0.05, 0.02))
    assert [(r["nfe"], r["label"]) for r in labels] == [(4, 0), (8, 1), (32, 1)]


def test_missing_nfe_and_errors(tmp_path):
    path = _clips(tmp_path, [["xvector_4090", "p1", "short", 4, 42, 0.9, 0.1, ""],
                             ["xvector_4090", "p1", "short", 32, 42, 0.9, 0.1, ""],
                             ["xvector_4090", "p2", "short", 4, 42, 0.9, 0.1, ""]])
    with pytest.raises(ValueError, match="missing NFE"):
        make_labels(load_clips(path))
    path = _clips(tmp_path, [["xvector_4090", "p1", "short", 4, 42, 0.9, 0.1, "boom"]])
    with pytest.raises(ValueError, match="scorer error"):
        load_clips(path)
    with pytest.raises(ValueError, match="no rows"):
        load_clips(path, run_id="nope")
