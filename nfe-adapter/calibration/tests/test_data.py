import numpy as np
import pytest

from nfe_calibration.data import DataError, load_predictions, write_predictions


def _write(tmp_path, text):
    p = tmp_path / "preds.csv"
    p.write_text(text, encoding="utf-8")
    return p


GOOD = """prompt_id,seed,nfe,p_pass,label,extra
p001,42,8,0.9,1,x
p001,42,4,0.6,0,x
p002,42,4,0.7,1,x
p002,42,8,0.95,1,x
"""


def test_loads_grid_sorted_by_budget(tmp_path):
    preds = load_predictions(_write(tmp_path, GOOD))
    assert preds.budgets == (4, 8)
    assert preds.keys == (("p001", 42), ("p002", 42))
    np.testing.assert_allclose(preds.p, [[0.6, 0.9], [0.7, 0.95]])
    np.testing.assert_array_equal(preds.y, [[0, 1], [1, 1]])
    assert preds.n_prompts == 2


def test_budget_subset(tmp_path):
    preds = load_predictions(_write(tmp_path, GOOD), budgets=[8])
    assert preds.budgets == (8,)
    with pytest.raises(DataError, match="not in the data"):
        load_predictions(_write(tmp_path, GOOD), budgets=[16])


@pytest.mark.parametrize("text, match", [
    ("prompt_id,seed,nfe,label\np1,1,4,1\n", "missing columns"),
    ("prompt_id,seed,nfe,p_pass,label\np1,1,4,1.2,1\n", "outside"),
    ("prompt_id,seed,nfe,p_pass,label\np1,1,4,nan,1\n", "outside"),
    ("prompt_id,seed,nfe,p_pass,label\np1,1,4,0.5,2\n", "0 or 1"),
    ("prompt_id,seed,nfe,p_pass,label\np1,1,4.5,0.5,1\n", "not an integer"),
    ("prompt_id,seed,nfe,p_pass,label\np1,1,4,0.5,1\np1,1,4,0.6,1\n", "duplicate"),
    ("prompt_id,seed,nfe,p_pass,label\np1,1,4,0.5,1\np1,1,8,0.6,1\np2,1,4,0.5,1\n", "every budget"),
    ("prompt_id,seed,nfe,p_pass,label\n", "no rows"),
])
def test_rejects_bad_files(tmp_path, text, match):
    with pytest.raises(DataError, match=match):
        load_predictions(_write(tmp_path, text))


def test_round_trip(tmp_path, preds):
    path = tmp_path / "out.csv"
    write_predictions(path, preds)
    back = load_predictions(path)
    assert back.keys == preds.keys and back.budgets == preds.budgets
    np.testing.assert_allclose(back.p, preds.p, atol=1e-6)
    np.testing.assert_array_equal(back.y, preds.y)
