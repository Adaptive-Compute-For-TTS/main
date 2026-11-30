"""A fresh clone must be able to verify and run the published model archive."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from training.predictor_bundle import PredictorBundle


def test_published_archive_matches_release_and_runs_from_extracted_files(tmp_path):
    directory = Path(__file__).resolve().parents[1] / 'model_artifacts/v1_candidate'
    report = json.loads((directory / 'release_report.json').read_text(encoding='utf-8'))
    path = directory / report['archive']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report['archive_sha256']
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        assert all((tmp_path / name).resolve().is_relative_to(tmp_path.resolve()) for name in archive.namelist())
        archive.extractall(tmp_path)
    bundle = tmp_path / 'NFE_Predictor_v1_Candidate'
    model = PredictorBundle(bundle)
    assert model.metadata['training_config']['epochs'] == 100
    assert model.metadata['training_config']['seed'] == 42
    result = model.score('The kettle is already on the stove.', 0)
    assert result['recommended_nfe'] is None and not result['deployment_ready']
    reproduce = json.loads((bundle / 'reproduce.json').read_text(encoding='utf-8'))
    assert reproduce['branch'] == 'rababb/feature/nfe-predictor-training'
    source_hash = hashlib.sha256((bundle / 'data/observations.training_v2.jsonl').read_bytes()).hexdigest()
    assert source_hash == model.metadata['source_sha256'] == reproduce['source_sha256']


def test_published_v1_1_selector_keeps_weights_and_returns_a_budget(tmp_path):
    project = Path(__file__).resolve().parents[1]
    directory = project / 'model_artifacts/v1_1_candidate'
    report = json.loads((directory / 'release_report.json').read_text(encoding='utf-8'))
    path = directory / report['archive']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report['archive_sha256']
    old = project / 'model_artifacts/v1_candidate/WATai_NFE_Predictor_v1_Candidate.zip'
    with zipfile.ZipFile(old) as before, zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        for name in ('model.npz', 'checkpoint.pt', 'preprocessing.json'):
            assert archive.read('NFE_Predictor_v1_1_Candidate/' + name) == before.read('NFE_Predictor_v1_Candidate/' + name)
        assert all((tmp_path / name).resolve().is_relative_to(tmp_path.resolve()) for name in archive.namelist())
        archive.extractall(tmp_path)
    command = [sys.executable, str(tmp_path / 'NFE_Predictor_v1_1_Candidate/predict.py'),
               '--prompt', 'The kettle is already on the stove.', '--patch-index', '0', '--experimental']
    completed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result['nfe'] == result['recommended_nfe'] == 4
    assert result['selection_mode'] == 'experimental_threshold'
    assert not result['threshold_calibrated'] and not result['deployment_ready']
