"""Signal diagnostics must detect signal changes without inventing verdicts."""
import numpy as np
import pytest

from quality_audit.waveform import spectral_diagnostics


def test_click_diagnostic_identifies_inserted_impulse():
    sr = 16000
    audio = .02 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr)
    clean = spectral_diagnostics(audio, sr)
    audio[8000] = .9
    clicked = spectral_diagnostics(audio, sr)
    assert clicked['max_sample_jump'] > clean['max_sample_jump'] * 100
    assert clicked['max_sample_jump_time_s'] == pytest.approx(.5, abs=1 / sr)
    assert 'quality_pass' not in clicked


def test_spectral_diagnostics_distinguish_tonal_audio_and_broadband_noise():
    sr = 16000
    tone = .1 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr)
    noise = np.random.default_rng(42).normal(0, .1, sr)
    a, b = spectral_diagnostics(tone, sr), spectral_diagnostics(noise, sr)
    assert b['active_spectral_flatness_median'] > a['active_spectral_flatness_median']
    assert b['active_high_frequency_fraction_p95'] > a['active_high_frequency_fraction_p95']


def test_silence_remains_a_measurement_and_invalid_audio_is_rejected():
    result = spectral_diagnostics(np.zeros(16000), 16000)
    assert result['rms'] == 0 and result['speech_activity_fraction'] == 0
    assert all(np.isfinite(v) for v in result.values())
    for samples in (np.array([]), np.array([np.nan]), np.zeros((2, 20))):
        with pytest.raises(ValueError, match='Finite'):
            spectral_diagnostics(samples, 16000)
