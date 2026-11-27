import numpy as np
import pytest

from nfe_calibration.data import DataError, Predictions, load_predictions, write_predictions


def _write(tmp_path, text):
    p = tmp_path / "preds.csv"
    p.write_text(text, encoding="utf-8")
    return p


REQUEST = """prompt_id,seed,nfe,p_pass,label,extra
p001,42,8,0.9,1,x
p001,42,4,0.6,0,x
p002,42,4,0.7,1,x
p002,42,8,0.95,1,x
"""

PATCH = """prompt_family_id,prompt_id,speaker_id,seed,patch_index,nfe,p_pass,label
famA,p1,s,42,1,4,0.2,0
famA,p1,s,42,1,8,0.7,
famA,p1,s,42,0,4,0.9,1
famA,p1,s,42,0,8,0.95,null
famA,p2,s,42,0,4,0.5,true
famA,p2,s,42,0,8,0.6,false
"""


def test_request_level_defaults(tmp_path):
    preds = load_predictions(_write(tmp_path, REQUEST))
    assert preds.budgets == (4, 8)
    assert preds.keys == (("p001", "p001", "", 42, 0), ("p002", "p002", "", 42, 0))
    np.testing.assert_allclose(preds.p, [[0.6, 0.9], [0.7, 0.95]])
    np.testing.assert_array_equal(preds.y, [[0, 1], [1, 1]])
    assert preds.mask.all() and not preds.is_patch_level
    assert preds.n_groups == 2 and len(preds.utterances()) == 2


def test_patch_level_order_mask_and_families(tmp_path):
    preds = load_predictions(_write(tmp_path, PATCH))
    assert [k[1:] for k in preds.keys] == [("p1", "s", 42, 0), ("p1", "s", 42, 1), ("p2", "s", 42, 0)]
    np.testing.assert_array_equal(preds.mask, [[True, False], [True, False], [True, True]])
    np.testing.assert_array_equal(preds.y, [[1, 0], [0, 0], [1, 0]])
    assert preds.is_patch_level and preds.n_groups == 1
    assert [u.tolist() for u in preds.utterances()] == [[0, 1], [2]]
    assert preds.fully_labeled.tolist() == [False, False, True]


def test_budget_subset(tmp_path):
    preds = load_predictions(_write(tmp_path, REQUEST), budgets=[8])
    assert preds.budgets == (8,)
    with pytest.raises(DataError, match="not in the data"):
        load_predictions(_write(tmp_path, REQUEST), budgets=[16])


@pytest.mark.parametrize("text, match", [
    ("prompt_id,seed,nfe,label\np1,1,4,1\n", "missing columns"),
    ("prompt_id,seed,nfe,p_pass,label\np1,1,4,1.2,1\n", "outside"),
    ("prompt_id,seed,nfe,p_pass,label\np1,1,4,nan,1\n", "outside"),
    ("prompt_id,seed,nfe,p_pass,label\np1,1,4,0.5,2\n", "0, 1 or empty"),
    ("prompt_id,seed,nfe,p_pass,label\np1,1,4.5,0.5,1\n", "not an integer"),
    ("prompt_id,seed,nfe,p_pass,label\np1,1,4,0.5,1\np1,1,4,0.6,1\n", "duplicate"),
    ("prompt_id,seed,nfe,p_pass,label\np1,1,4,0.5,1\np1,1,8,0.6,1\np2,1,4,0.5,1\n", "every budget"),
    ("prompt_id,seed,nfe,p_pass,label,patch_index\np1,1,4,0.5,1,-1\n", "negative"),
    ("prompt_id,prompt_family_id,seed,nfe,p_pass,label\np1,a,1,4,0.5,1\np1,b,1,8,0.5,1\n", "two families"),
    ("prompt_id,seed,nfe,p_pass,label\n", "no rows"),
])
def test_rejects_bad_files(tmp_path, text, match):
    with pytest.raises(DataError, match=match):
        load_predictions(_write(tmp_path, text))


def test_unknown_must_be_zero():
    with pytest.raises(DataError, match="unknown labels"):
        Predictions((("f", "p", "", 1, 0),), (4,), np.array([[0.5]]), np.array([[1]]), np.array([[False]]))


@pytest.mark.parametrize("fixture", ["preds", "patch_preds"])
def test_round_trip(tmp_path, fixture, request):
    preds = request.getfixturevalue(fixture)
    path = tmp_path / "out.csv"
    write_predictions(path, preds)
    back = load_predictions(path)
    assert back.keys == preds.keys and back.budgets == preds.budgets
    np.testing.assert_allclose(back.p, preds.p, atol=1e-6)
    np.testing.assert_array_equal(back.y, preds.y)
    np.testing.assert_array_equal(back.mask, preds.mask)
