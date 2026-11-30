"""The frozen candidate is reproducible, portable and honest about readiness."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from experiments.build_candidate import build_candidate
from training.predictor_bundle import PredictorBundle

DATA = Path(__file__).resolve().parents[1] / 'datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl'


@pytest.fixture(scope='module')
def candidate(tmp_path_factory):
    directory = tmp_path_factory.mktemp('candidate') / 'release'
    report = build_candidate(DATA, directory, epoch_budgets=(1,), seeds=(42,), profile_repeats=2)
    return directory, report


def test_candidate_preserves_training_scope_and_rejects_unknown_heads(candidate):
    directory, report = candidate
    assert report['selected_seed'] == 42 and report['selected_epoch_budget'] == 1
    assert report['validation']['development_folds_used_for_selection']
    assert not report['validation']['quality_gate']['passed']
    assert not report['validation']['final_test_evaluated']
    assert not report['validation']['quality_team_protocol_approved']
    runtime = PredictorBundle(directory / 'NFE_Predictor_v1_Candidate')
    result = runtime.score('The kettle is already on the stove.', 0)
    assert result['recommended_nfe'] is None and not result['deployment_ready']
    assert result['supported_budgets'] == [4, 8, 16, 32]
    assert all(result['pass_probabilities'][str(b)] is None for b in (6, 10, 12, 20, 24))
    assert all(0 <= result['pass_probabilities'][str(b)] <= 1 for b in (4, 8, 16, 32))
    assert not result['outside_training_feature_range']
    assert runtime.score('x' * 1000, 0)['outside_training_feature_range']


def test_frozen_bundle_runs_without_repository_or_torch(candidate, tmp_path):
    directory, _ = candidate
    bundle = directory / 'NFE_Predictor_v1_Candidate'
    command = (
        'import sys,json;sys.path.insert(0,sys.argv[1]);'
        'from predict import PredictorBundle;'
        'print(json.dumps(PredictorBundle(sys.argv[1]).score("Hello",0)));'
        'assert "torch" not in sys.modules'
    )
    completed = subprocess.run([sys.executable, '-c', command, str(bundle)],
                               cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)['recommended_nfe'] is None


def test_bundle_detects_changed_weights_and_invalid_input(candidate, tmp_path):
    directory, _ = candidate
    bundle = directory / 'NFE_Predictor_v1_Candidate'
    runtime = PredictorBundle(bundle)
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError, match='nonnegative integer'):
            runtime.score('Hello', invalid)
    with pytest.raises(TypeError, match='string'):
        runtime.score(None, 0)
    # A copied artifact has changed bytes; this is never the actual saved run.
    import shutil
    copied = tmp_path / 'changed'
    shutil.copytree(bundle, copied)
    (copied / 'model.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        PredictorBundle(copied)


def test_candidate_rejects_overwriting_and_seed_cherry_picking(candidate):
    directory, _ = candidate
    with pytest.raises(ValueError, match='never overwritten'):
        build_candidate(DATA, directory)
    with pytest.raises(ValueError, match='fixed'):
        build_candidate(DATA, directory / 'bad-seeds', seeds=(43,))


def test_versioned_candidate_reproduction_uses_the_actual_source(tmp_path):
    import shutil
    import zipfile
    source=tmp_path/'reviewed-corrections.jsonl'
    shutil.copyfile(DATA,source)
    output=tmp_path/'versioned'
    result=build_candidate(source,output,epoch_budgets=(1,),seeds=(42,),profile_repeats=2,version='v2-csv9-research')
    bundle=output/'NFE_Predictor_v2-csv9-research_Candidate'
    metadata=json.loads((bundle/'metadata.json').read_text())
    assert metadata['model_version']=='watai-nfe-predictor-v2-csv9-research-candidate'
    command=json.loads((bundle/'reproduce.json').read_text())['command']
    assert str(source.resolve()) in command and '--version v2-csv9-research' in command
    with zipfile.ZipFile(result['archive']) as archive:
        assert all(name.startswith(bundle.name+'/') for name in archive.namelist())


@pytest.mark.parametrize('version',['../outside','v2/unsafe','',None])
def test_candidate_version_cannot_escape_the_output_directory(tmp_path,version):
    output=tmp_path/'must-not-be-created'
    with pytest.raises(ValueError,match='safe filename'):
        build_candidate(DATA,output,version=version)
    assert not output.exists()
