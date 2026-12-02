import importlib.util
import json
from pathlib import Path

from nfe_calibration.data import load_predictions

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "convert_heldout_predictions.py"


def _module():
    spec = importlib.util.spec_from_file_location("convert_heldout_predictions", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(fam, seed, pidx, nfe, p, ok):
    return {"prompt_family_id": fam, "prompt_id": fam, "seed": seed, "patch_index": pidx, "nfe": nfe,
            "pass_probability": p, "quality_pass": ok}


def test_converts_complete_contexts_as_isolated_utterances(tmp_path):
    rows = [_row("f1", 42, 3, b, 0.5 + b / 100, b >= 16) for b in (4, 8, 16, 32)]
    rows += [_row("f1", 42, 9, b, 0.9, True) for b in (4, 8, 16, 32)]
    rows += [_row("f2", 43, 0, b, 0.2, False) for b in (4, 32)]  # incomplete: dropped
    src = tmp_path / "heldout.json"
    src.write_text(json.dumps({"all_heldout_predictions": rows, "scope": "test"}))
    out = tmp_path / "preds.csv"
    info = _module().convert(src, out, [4, 8, 16, 32])
    assert (info["contexts"], info["kept_contexts"], info["kept_families"]) == (3, 2, 1)
    assert info["dropped_contexts_with_budgets_present"] == {"f2 seed 43 patch 0": [4, 32]}
    preds = load_predictions(out)
    assert preds.budgets == (4, 8, 16, 32) and len(preds.keys) == 2
    assert len(preds.utterances()) == 2  # each isolated context is its own utterance: no switches
    assert preds.y[0].tolist() == [0, 0, 1, 1] and preds.mask.all()
