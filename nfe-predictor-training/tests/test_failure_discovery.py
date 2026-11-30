"""Search flags must never manufacture labels or override reviewed evidence."""
from copy import deepcopy

import pytest

from quality_audit.search_failures import finding, recovery_candidates, reviewed_recoveries


def fixture():
    row={'nfe':4,'matched_context':True,'match_errors':[], 'audio_integrity_verified':True,
         'reference_quality':{'wer':0.,'cer':0.},'candidate_quality':{'wer':0.,'cer':0.},
         'reference_validation':{'ok':True},'candidate_validation':{'ok':True},'quality_pass':None}
    diagnostic={'diagnostics':{'reference_minus_candidate:tts_naturalness:mos_pred':.1,
                              'aligned_log_mel_rmse_db':1.,'aligned_ending_400ms_log_mel_rmse_db':1.}}
    return row,diagnostic


def test_large_naturalness_drop_is_a_flag_and_never_a_quality_label():
    row,d=fixture();before=deepcopy(row)
    d['diagnostics']['reference_minus_candidate:tts_naturalness:mos_pred']=1.4
    result=finding(row,d)
    assert result['automatic_status']=='flagged_for_listening'
    assert result['human_quality_pass'] is None and not result['new_listening_label_created']
    assert 'quality_pass' not in result and row==before


@pytest.mark.parametrize('case',['missing_asr','unmatched','missing_spectrum','unverified_audio'])
def test_missing_evidence_is_not_an_automatic_success(case):
    row,d=fixture()
    if case=='missing_asr': row['candidate_quality']['wer']=None
    if case=='unmatched': row['matched_context']=False
    if case=='missing_spectrum': d['diagnostics']['aligned_log_mel_rmse_db']=None
    if case=='unverified_audio': row['audio_integrity_verified']=False
    assert finding(row,d)['automatic_status']=='insufficient_evidence'


def test_a_bad_reference_is_not_attributed_to_the_low_budget_intervention():
    row,d=fixture();row['reference_quality']['wer']=.8
    result=finding(row,d)
    assert result['automatic_status']=='reference_problem'
    assert result['human_quality_pass'] is None


def test_reference_self_comparison_does_not_override_absolute_errors():
    row,d=fixture();row['nfe']=32;row['reference_quality']['wer']=.8;row['candidate_quality']['wer']=.8
    assert finding(row,d)['automatic_status']=='reference_problem'


def test_invalid_candidate_is_flagged_even_when_asr_was_deliberately_skipped():
    row,d=fixture();row['candidate_validation']={'ok':False,'flags':['too_short']};row['candidate_quality']=None
    result=finding(row,d)
    assert result['automatic_status']=='flagged_for_listening'
    assert 'candidate_signal_screen_failed' in result['automatic_issues']
    assert result['human_quality_pass'] is None


def test_automatic_clean_result_does_not_erase_a_human_failure():
    row,d=fixture();row['quality_pass']=False
    result=finding(row,d)
    assert result['automatic_status']=='no_issue_detected' and result['human_quality_pass'] is False


def test_recovery_search_rejects_known_human_contradictions():
    low={'nfe':4,'comparison_id':'synthetic','prompt_id':'fixture','seed':44,'patch_index':0,
         'automatic_status':'flagged_for_listening','search_priority':3.,'human_quality_pass':None}
    high={**low,'nfe':16,'automatic_status':'no_issue_detected'}
    assert len(recovery_candidates([low,high]))==1
    assert not recovery_candidates([{**low,'human_quality_pass':True},high])
    assert not recovery_candidates([low,{**high,'human_quality_pass':False}])
    assert recovery_candidates([{**low,'human_quality_pass':False},{**high,'human_quality_pass':True}])[0]['human_confirmed_recovery']


def test_actual_reviewed_recovery_includes_reference32_and_preserves_unknown_lower_budgets():
    base={'comparison_id':'synthetic','prompt_id':'fixture','seed':44,'patch_index':0,
          'automatic_status':'no_issue_detected'}  # a proxy may miss the heard problem
    records=[{**base,'nfe':b,'human_quality_pass':q} for b,q in [(4,False),(8,None),(16,False),(32,True)]]
    report=reviewed_recoveries(records)[0]
    assert report['lowest_observed_passing_budget']==32
    assert report['unresolved_tested_lower_budgets']==[8]
    assert not report['all_tested_lower_budgets_reviewed_fail']
    records[1]['human_quality_pass']=False
    assert reviewed_recoveries(records)[0]['all_tested_lower_budgets_reviewed_fail']
    records[0]['human_quality_pass']=None
    assert reviewed_recoveries(records)==[]


def test_unreviewed_v1_acoustic_path_preserves_schema_labels_and_audio_hashes(tmp_path,monkeypatch):
    import hashlib
    import json
    import numpy as np
    import soundfile as sf
    import quality_audit.score_discovery as scorer
    from training.pilot import build_observation,dump_jsonl
    from tests.test_patch_pilot import sample_run

    samples=np.linspace(-.1,.1,1600,dtype='float32')
    audio=tmp_path/'synthetic.wav';sf.write(audio,samples,16000,subtype='FLOAT')
    baseline=sample_run(target=0,budget=32)
    baseline.update(audio_path=str(audio),audio_sha256=hashlib.sha256(samples.tobytes()).hexdigest(),sample_rate=16000)
    row=build_observation(prompt={'id':'fixture','text':'Synthetic fixture only'},seed=44,speaker_id='fixture',
                          patch_index=0,budget=32,candidate=baseline,reference=baseline,
                          checkpoint_id='fixture',conditioning_id='fixture')
    source=tmp_path/'observations.jsonl';dump_jsonl(source,[row])
    original=source.read_bytes()
    def fake_nisqa(paths,unused_source,unused_output):
        return {'scores':{str(p):{'tts_naturalness:mos_pred':3.} for p in paths},
                'human_listening_performed':False}
    monkeypatch.setattr(scorer,'score_files',fake_nisqa)
    monkeypatch.setattr(scorer,'contour_features',lambda samples,rate:{})
    monkeypatch.setattr(scorer,'compare_contours',lambda *a,**k:{'aligned_log_mel_rmse_db':0.})
    result=scorer.run(source,tmp_path,tmp_path/'evidence',tmp_path/'fake-unread-source')
    assert result['human_labels_created']==0 and result['observations']==1
    assert source.read_bytes()==original
    output=json.loads((tmp_path/'evidence/diagnostics.jsonl').read_text())
    assert output['quality_pass'] is None and not output['new_listening_label_created']
    assert json.loads(source.read_text())['schema_version']=='patch-nfe-v1'
    sf.write(audio,samples*.5,16000,subtype='FLOAT')
    with pytest.raises(ValueError,match='waveform identity'):
        scorer.run(source,tmp_path,tmp_path/'must-not-score-tampered-audio',tmp_path/'unused')
