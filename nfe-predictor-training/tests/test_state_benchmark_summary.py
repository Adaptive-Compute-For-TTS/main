import pytest
from scripts.benchmark_state_policy import summarize_trials


def trials(repeats):
    return [dict(prompt_id='synthetic',seed=7,mode=mode,wall_s=seconds,
                 audio_sha256=mode,nfe_per_patch=nfes,emitted_nfe=sum(nfes))
            for _ in range(repeats) for mode,seconds,nfes in
            [('fixed_32',10,[32,32]),('adaptive',8,[32,4])]]


def test_one_audio_pair_cannot_claim_repeatability_or_speedup():
    records=trials(1);records[0]['wall_s']=None  # A verified recorded reference has no new generation time.
    result=summarize_trials(records,[('synthetic',7)],1,quality_only=True)[1]
    assert result['emitted_nfe_saved_fraction']==.4375
    assert result['time_saved_fraction'] is None
    assert result['repeated_waveform_hash_exact'] is None
    assert result['wall_s_median'] is None and not result['repeatability_checked']


def test_timed_repeats_and_reference_equivalence_are_checked():
    records=trials(2)
    result=summarize_trials(records,[('synthetic',7)],2)[1]
    assert result['time_saved_fraction']==pytest.approx(.2)
    assert result['repeated_waveform_hash_exact']
    records[-1]['audio_sha256']='different'
    with pytest.raises(RuntimeError,match='replay'):summarize_trials(records,[('synthetic',7)],2)
    records=trials(1);records[1].update(nfe_per_patch=[32,32],emitted_nfe=64)
    with pytest.raises(RuntimeError,match='canonical'):summarize_trials(records,[('synthetic',7)],1,quality_only=True)
    with pytest.raises(ValueError):summarize_trials(trials(1),[('synthetic',7)],2)
