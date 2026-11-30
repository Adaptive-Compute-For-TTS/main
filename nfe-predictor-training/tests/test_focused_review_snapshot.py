"""The new real listening evidence must survive export and Git byte-for-byte."""
import csv
import hashlib
import json
from pathlib import Path

from training.targets import read_observations, build_targets

BASE=Path(__file__).resolve().parents[1]/'datasets/patch_pilot_v1/review_updates'


def test_focused_actual_reviews_are_bound_and_never_overridden_by_asr():
    folder=BASE/'2026-11-30_focused2'
    manifest=json.loads((folder/'manifest.json').read_text())
    for name,digest in manifest['files'].items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest
    with (folder/'human_review_evidence.csv').open(encoding='utf-8-sig',newline='') as fp:
        reviews={(r['comparison_id'],int(r['nfe'])):r for r in csv.DictReader(fp)}
    rows=read_observations(folder/'observations.training_v2.jsonl')
    assert len(rows)==36
    assert sum(r['quality_pass'] is True for r in rows)==15
    assert sum(r['quality_pass'] is False for r in rows)==9
    for row in rows:
        review=reviews.get((row['comparison_id'],row['nfe']))
        if review is None:
            assert row['quality_pass'] is None
        else:
            assert row['quality_pass']==(review['listening_pass']=='pass')
            for key in ('experiment_id','candidate_audio_sha256','reference_audio_sha256','anchor_state_hash','noise_hash'):
                assert row[key]==row['manual_review'][key]==review[key]
            assert row['manual_review']['listening_attested']
        assert not row['quality_team_protocol_approved']
    assert sum(r['automatic_human_disagreement'] for r in rows)==8


def test_combined_snapshot_keeps_old_rows_and_masks_unknown_outcomes():
    combined=read_observations(BASE/'2026-11-30_state_v1/observations.training_v2.jsonl')
    old=read_observations(BASE/'2026-11-30_csv10/observations.training_v2.jsonl')
    assert combined[:len(old)]==old
    examples=build_targets(combined)
    assert len(combined)==324 and sum(sum(e.mask) for e in examples)==70
    assert sum(r['quality_pass'] is False for r in combined)==18
    assert len({e.prompt_family_id for e in examples if any(e.mask)})==5
