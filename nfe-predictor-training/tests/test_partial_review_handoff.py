"""Audit actual partial-review evidence and the CPU-only smoke entrypoint."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch

from training.contracts import CANDIDATE_NFES
from training.pilot import stable_hash
from training.pilot_labels import QualityPolicy, provisional_label
from training.targets import build_targets, read_observations

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / 'datasets/patch_pilot_v1/initial_handoff'
DATA = HANDOFF / 'observations.training_v2.jsonl'


def test_shared_evidence_hashes_and_collection_identity():
    manifest = json.loads((HANDOFF / 'handoff_manifest.json').read_text())
    for filename, digest in manifest['files'].items():
        assert hashlib.sha256((HANDOFF / filename).read_bytes()).hexdigest() == digest
    protocol = json.loads((HANDOFF / 'quality_protocol.initial_testing.json').read_text())
    assert protocol['review_csv_sha256'] == manifest['files']['human_review_evidence.csv']
    assert not protocol['quality_team_approved']
    assert not manifest['independent_train_validation_test_ready']
    equivalence = json.loads((HANDOFF / 'executor_equivalence.json').read_text())
    assert equivalence['passed'] is True
    assert equivalence['canonical_audio_sha256'] == equivalence['recorder_audio_sha256']
    for row in read_observations(DATA):
        assert stable_hash(row['generation_config']) == row['experiment_id'] == equivalence['experiment_id']
        assert row['matched_context'] and not row['match_errors']


def test_partial_labels_match_actual_reviews_and_keep_unknown_masks():
    with (HANDOFF / 'human_review_evidence.csv').open(encoding='utf-8-sig', newline='') as fp:
        reviews = {(r['comparison_id'], int(r['nfe'])): r for r in csv.DictReader(fp)}
    rows = read_observations(DATA)
    assert len(rows) == len(reviews) == 288
    for row in rows:
        review = reviews[(row['comparison_id'], row['nfe'])]
        verdict = review['listening_pass']
        manual = row['manual_review']
        assert row['quality_team_protocol_approved'] is False
        if not verdict:
            assert manual is None and row['quality_pass'] is None
            continue
        for key in ('experiment_id', 'candidate_audio_sha256', 'reference_audio_sha256',
                    'anchor_state_hash', 'noise_hash', 'reviewer_id', 'reviewed_at', 'notes'):
            assert manual[key] == review[key]
        assert manual['recorded_verdict'] == verdict
        if verdict == 'unknown':
            assert row['quality_pass'] is None
        else:
            assert review['listening_attested'] == 'true'
            assert manual['listening_pass'] == (verdict == 'pass')
            policy = QualityPolicy(**row['label_policy'])
            outcome, _ = provisional_label(
                row, row['candidate_validation'], row['reference_validation'],
                row['candidate_quality'], row['reference_quality'], policy,
                listening_pass=manual['listening_pass'])
            assert row['quality_pass'] is outcome
    coverage = json.loads((HANDOFF / 'handoff_manifest.json').read_text())['coverage']
    assert sum(r['quality_pass'] is True for r in rows) == coverage['pass']
    assert sum(r['quality_pass'] is False for r in rows) == 2
    examples = build_targets(rows)
    assert sum(sum(e.mask) for e in examples) == coverage['pass'] + coverage['fail']
    for example in examples:
        for row in example.observations:
            i = CANDIDATE_NFES.index(row['nfe'])
            assert example.mask[i] == int(row['quality_pass'] is not None)
    # Both newly heard failures passed automatic ASR checks. Listening must win.
    for row in (r for r in rows if r['quality_pass'] is False):
        policy = QualityPolicy(**{**row['label_policy'], 'require_listening_review': False})
        automatic, _ = provisional_label(
            row, row['candidate_validation'], row['reference_validation'],
            row['candidate_quality'], row['reference_quality'], policy)
        assert automatic is True


def test_cpu_smoke_reproduces_weights_without_claiming_validation(tmp_path):
    outputs = [tmp_path / 'first', tmp_path / 'repeat']
    for output in outputs:
        completed = subprocess.run(
            [sys.executable, str(ROOT / 'scripts/train_partial_review_smoke.py'),
             '--output', str(output), '--epochs', '2'],
            cwd=tmp_path, capture_output=True, text=True, timeout=120)
        assert completed.returncode == 0, completed.stderr
        report = json.loads((output / 'report.json').read_text())
        coverage = json.loads((HANDOFF / 'handoff_manifest.json').read_text())['coverage']
        assert report['observed_labels'] == coverage['pass'] + coverage['fail']
        assert report['unknown_logits_have_zero_loss_gradient']
        assert report['checkpoint_roundtrip_exact']
        assert not report['validation_evaluated'] and not report['test_evaluated']
        assert not report['deployment_ready']
    checkpoints = [torch.load(p / 'checkpoint.pt', map_location='cpu', weights_only=True)
                   for p in outputs]
    for name, tensor in checkpoints[0]['model_state_dict'].items():
        assert torch.equal(tensor, checkpoints[1]['model_state_dict'][name])
    assert checkpoints[0]['metadata']['selection_eligible_budgets'] == []


def test_cpu_smoke_rejects_overwriting_previous_run(tmp_path):
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'scripts/train_partial_review_smoke.py'),
         '--output', str(tmp_path)], capture_output=True, text=True, timeout=120)
    assert completed.returncode != 0
    assert 'existing runs are never overwritten' in completed.stderr
