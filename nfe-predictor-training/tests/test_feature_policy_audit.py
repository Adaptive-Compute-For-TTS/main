"""Feature policy accounting must bind labels and preserve unknown coverage."""
import json
from pathlib import Path

import pytest

from experiments.feature_policy_audit import audit
from experiments.partial_review import run

PROJECT=Path(__file__).resolve().parents[1]


def test_different_label_snapshot_is_rejected_before_models_are_loaded(tmp_path):
    source=tmp_path/'empty.jsonl';source.write_text('')
    study=tmp_path/'study';study.mkdir()
    (study/'report.json').write_text(json.dumps({'source_sha256':'wrong-snapshot'}))
    with pytest.raises(ValueError,match='different label snapshot'):
        audit(study,source,tmp_path/'unused',tmp_path/'unused',tmp_path/'must-not-exist')
    assert not (tmp_path/'must-not-exist').exists()


def test_frozen_fold_policy_audit_keeps_unknowns_and_training_scope(tmp_path):
    source=PROJECT/'datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl'
    study=tmp_path/'small-study'
    run(source,study,specs=('text5',),seeds=(42,),epochs=1,profile_repeats=2)
    result=audit(study,source,PROJECT/'docs/results/partial_review_csv5_automatic_audit.jsonl',
                 PROJECT/'docs/results/paired_audio_quality_csv5_diagnostics.jsonl',tmp_path/'audit')
    assert result['models_evaluated']==3 and len(result['summaries'])==6
    assert result['human_labels_created']==0 and not result['final_test_evaluated']
    for row in result['summaries']:
        assert row['known_pass']+row['known_fail']+row['unknown']==row['comparisons']
        assert row['unknown']>0 and row['label_coverage']<1
        if row['scope']=='development_family_holdout':
            assert row['comparisons']==12
            assert row['known_outcomes_outside_training_families']==row['known_pass']+row['known_fail']
