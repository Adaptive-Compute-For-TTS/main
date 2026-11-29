"""Training/export integration on artificial fixtures, never audio-quality results."""
import csv
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from experiments.feature_bundle import load_features, save_features, vector
from experiments.feature_sets import build, with_static_embeddings
from experiments.train_predictor import SMOKE_PROTOCOL, run_experiment, synthetic_observations
from features.embeddings import StaticEmbeddings, WordPiece
from training.targets import build_targets
from training.train import TrainingConfig, prepare_data

TEXTS = ["Hello world!", "NASA has 5 ships, really?", "Plain.", "Longer words and unusual punctuation...", "Next 12."]


@pytest.mark.parametrize("spec", ["text5", "rich", "text5+rich", "pca3(text5+rich)", "text5+pca2(rich)"])
def test_feature_export_freezes_the_fitted_transform(tmp_path, spec):
    fitted = build(spec)(TEXTS)
    save_features(fitted, tmp_path)
    restored = load_features(tmp_path)
    assert restored.names == fitted.names
    for text in [*TEXTS, "Completely unseen 99?", ""]:
        np.testing.assert_array_equal(restored(text), fitted(text))
    dims = len(fitted.names) + 1
    np.testing.assert_allclose(vector(restored, TEXTS[0], 2, np.zeros(dims), np.ones(dims)),
                               [*fitted(TEXTS[0]), 2])
    with pytest.raises(ValueError, match="patch_index"):
        vector(restored, "hello", True, np.zeros(dims), np.ones(dims))


@pytest.mark.parametrize("spec", ["tiny", "tiny.raw", "pca2(tiny.raw)", "text5+pca2(tiny)"])
def test_optional_embeddings_and_folded_pca_export_without_external_model(tmp_path, spec):
    tokenizer = WordPiece({"[UNK]": 0, "hello": 1, "world": 2, "plain": 3, "longer": 4})
    model = StaticEmbeddings("tiny", tokenizer, np.arange(15).reshape(5, 3) / 7, True)
    fitted = build(spec, with_static_embeddings({"tiny": model}))(TEXTS)
    save_features(fitted, tmp_path)
    restored = load_features(tmp_path)
    for text in [*TEXTS, "unknown", ""]:
        np.testing.assert_allclose(restored(text), fitted(text), atol=1e-12)


def _run(rows, directory, **kwargs):
    return run_experiment(rows, directory, smoke=True, specs=("text5", "pca2(text5+rich)"),
                          seeds=(42,), config=TrainingConfig(epochs=2), profile_repeats=2, **kwargs)


def test_full_experiment_exports_and_masks_unsupported_heads(tmp_path):
    output = tmp_path / "smoke"
    report = _run(synthetic_observations(8), output)
    assert report["synthetic"] and not report["conclusive"] and not report["deployment_ready"]
    assert report["selected_model"] is None
    assert report["selection_eligible_budgets"] == [4, 8, 16, 32]
    assert len(report["model_budgets"]) == 9
    for candidate in report["candidates"]:
        directory = output / candidate["directory"]
        assert (directory / "checkpoint.pt").exists()
        with np.load(directory / "model.npz", allow_pickle=False) as z:
            assert z["W2"].shape[1] == 9
        metadata = json.loads((directory / "metadata.json").read_text())
        assert metadata["deployment_ready"] is False
        assert metadata["label_protocol"] == SMOKE_PROTOCOL
        from models.mlp import PatchNFEPredictor
        saved = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)
        restored_model = PatchNFEPredictor(**metadata["model_config"])
        restored_model.load_state_dict(saved["model_state_dict"])
        assert restored_model(torch.zeros(2, metadata["model_config"]["input_dim"])).shape == (2, 9)
        assert not (directory / "policy.json").exists()
        with (directory / "selection_audit.csv").open(newline="", encoding="utf-8") as fp:
            assert all(int(r["chosen_nfe"]) in (4, 8, 16, 32) for r in csv.DictReader(fp))
        with (directory / "predictions.csv").open(newline="", encoding="utf-8") as fp:
            unobserved = [r for r in csv.DictReader(fp) if r["nfe"] == "6"]
        assert unobserved and all(r["observed"] == "0" and r["quality_pass"] == "" for r in unobserved)
        assert candidate["per_budget_test"]["6"]["observed"] == 0
        assert candidate["timing"]["numpy_forward"]["p95_ms"] > 0
    with pytest.raises(ValueError, match="new output directory"):
        _run(synthetic_observations(8), output)


def test_real_training_rejects_synthetic_or_unapproved_protocol(tmp_path):
    rows = synthetic_observations(8)
    for protocol in (None, SMOKE_PROTOCOL, "pilot-auto-unapproved-v1", "wrong-version"):
        with pytest.raises(ValueError, match="team-approved"):
            run_experiment(rows, tmp_path / "must-not-exist", approved_protocol=protocol)
    assert not (tmp_path / "must-not-exist").exists()
    with pytest.raises(ValueError, match="own synthetic fixtures"):
        _run([{**r, "label_protocol": "other"} for r in rows], tmp_path / "bad")


def test_reviewed_input_route_requires_explicit_protocol_and_stays_undeployed(tmp_path):
    # A mock approved protocol for a unit test, not real reviewed observations.
    rows = [{**r, "label_protocol": "fixture-approved-v1"} for r in synthetic_observations(8)]
    report = run_experiment(rows, tmp_path / "fixture", approved_protocol="fixture-approved-v1",
                            specs=("text5",), seeds=(42,), config=TrainingConfig(epochs=1), profile_repeats=2)
    assert not report["synthetic"] and not report["deployment_ready"]
    assert report["status"] == "reviewed_data_experiment_requires_team_review"
    assert report["selected_model"] == report["validation_candidate"]
    assert report["selected_model"] is not None


def test_synthetic_cli_writes_a_marked_report(tmp_path, capsys):
    from experiments.train_predictor import main
    output = tmp_path / "cli"
    assert main(["--synthetic-smoke", "--output", str(output), "--features", "text5",
                 "--seeds", "42", "--epochs", "1", "--profile-repeats", "2"]) == 0
    assert json.loads((output / "report.json").read_text())["selected_model"] is None
    assert "synthetic_pipeline_check_only" in capsys.readouterr().out


def test_test_labels_cannot_change_training_or_validation_choice(tmp_path):
    rows = synthetic_observations(8)
    split = prepare_data(build_targets(rows)).assignments
    changed = [{**r, "quality_pass": not r["quality_pass"]} if split[r["prompt_id"]] == "test" else dict(r)
               for r in rows]
    first = _run(rows, tmp_path / "one")
    second = _run(changed, tmp_path / "two")
    assert first["validation_candidate"] == second["validation_candidate"]
    for a, b in zip(first["candidates"], second["candidates"]):
        assert a["validation_choice"] == b["validation_choice"]
        assert a["validation_brier"] == b["validation_brier"]
        with np.load(tmp_path / "one" / a["directory"] / "model.npz") as one:
            with np.load(tmp_path / "two" / b["directory"] / "model.npz") as two:
                assert all(np.array_equal(one[k], two[k]) for k in one.files)


def test_feature_runtime_does_not_import_torch(tmp_path):
    fitted = build("pca2(text5+rich)")(TEXTS)
    save_features(fitted, tmp_path)
    code = ("import sys; from experiments.feature_bundle import load_features; "
            "from pathlib import Path; model=load_features(Path(sys.argv[1])); "
            "assert len(model('Hello!')) == 2; assert 'torch' not in sys.modules")
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)


def test_unknown_labels_are_not_reported_as_quality_failures():
    from experiments.train_predictor import _selection
    example = build_targets(synthetic_observations(8))[0]
    # Force selection of the unobserved NFE 6 to check audit semantics directly.
    probability = torch.zeros(1, 9)
    probability[0, 1] = 1
    metrics, records = _selection(probability, [example], [0, 1, 8], (4, 6, 32), 32, 32, .5)
    assert metrics["unknown_selected_outcomes"] == 1
    assert metrics["paired_observed"] == metrics["adaptive_failures"] == metrics["new_quality_failures"] == 0
    assert records[0]["quality_pass"] is None
    from experiments.train_predictor import failure_analysis
    group = failure_analysis(records)["chosen_nfe"]["6"]
    assert group["unknown_selected"] == 1 and group["new_failures"] == group["failures"] == 0
