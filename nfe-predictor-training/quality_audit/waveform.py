"""Waveform, spectral and aligned pitch diagnostics for paired generated audio.

Distances measure differences, not whether a speaker's intonation is correct.
These outputs must not enter a predictor that runs before audio generation.
"""
from __future__ import annotations

import numpy as np


def _audio(samples, sample_rate):
    value = np.asarray(samples, dtype=np.float64)
    if (value.ndim != 1 or not len(value) or not np.isfinite(value).all()
            or type(sample_rate) is not int or sample_rate < 1000):
        raise ValueError('Finite nonempty mono samples and an integer sample rate >= 1000 are required')
    return value


def _longest_run(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int(np.max(stops - starts)) if len(starts) else 0


def spectral_diagnostics(samples, sample_rate):
    """NumPy-only signal diagnostics with explicit time and frequency units."""
    value = _audio(samples, sample_rate)
    length, hop = max(16, round(.04 * sample_rate)), max(1, round(.01 * sample_rate))
    padded = np.pad(value, (length // 2, length // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, length)[::hop]
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    n_fft = 2 ** int(np.ceil(np.log2(length)))
    power = np.abs(np.fft.rfft(frames * np.hanning(length), n=n_fft)) ** 2
    frequency = np.fft.rfftfreq(n_fft, 1 / sample_rate)
    total = power.sum(axis=1)
    active = rms > max(float(rms.max()) * .03, 1e-6)
    flatness = np.exp(np.mean(np.log(np.maximum(power, 1e-20)), axis=1)) / np.maximum(power.mean(axis=1), 1e-20)
    normalized = np.sqrt(power) / np.maximum(np.sqrt(power).sum(axis=1, keepdims=True), 1e-20)
    flux = np.r_[0., np.sqrt(np.mean(np.diff(normalized, axis=0) ** 2, axis=1))]
    high_frequency = power[:, frequency >= min(6000, .35 * sample_rate)].sum(axis=1) / np.maximum(total, 1e-20)
    jumps = np.abs(np.diff(value))
    maximum_index = int(np.argmax(jumps)) if len(jumps) else 0
    active_flatness = flatness[active]
    end_frames = max(1, round(.4 * sample_rate / hop))
    last_rms = rms[-end_frames:]
    return {
        'duration_s': len(value) / sample_rate,
        'peak_absolute': float(np.abs(value).max()),
        'clipped_fraction': float(np.mean(np.abs(value) >= .999)),
        'rms': float(np.sqrt(np.mean(value ** 2))),
        'max_sample_jump': float(jumps.max()) if len(jumps) else 0.,
        'max_sample_jump_time_s': (maximum_index + .5) / sample_rate if len(jumps) else 0.,
        'active_spectral_flatness_median': float(np.median(active_flatness)) if active.any() else 0.,
        'active_high_frequency_fraction_p95': float(np.quantile(high_frequency[active], .95)) if active.any() else 0.,
        'active_spectral_flux_p95': float(np.quantile(flux[active], .95)) if active.any() else 0.,
        'longest_low_energy_run_ms': _longest_run(~active) * hop / sample_rate * 1000,
        'ending_400ms_rms': float(np.sqrt(np.mean(last_rms ** 2))),
        'ending_to_peak_rms_ratio': float(last_rms[-1] / max(float(rms.max()), 1e-20)),
        'speech_activity_fraction': float(active.mean()),
        'frame_length_ms': length / sample_rate * 1000, 'hop_ms': hop / sample_rate * 1000,
    }


def contour_features(samples, sample_rate):
    """Optional librosa pYIN/log-mel features, resampled to 16 kHz for audit."""
    import librosa
    value = _audio(samples, sample_rate).astype(np.float32)
    if sample_rate != 16000:
        value = librosa.resample(value, orig_sr=sample_rate, target_sr=16000, res_type='soxr_hq')
    mel = librosa.feature.melspectrogram(y=value, sr=16000, n_fft=1024, hop_length=320,
                                       win_length=1024, n_mels=40, fmin=50, fmax=7600)
    log_mel = librosa.power_to_db(mel, ref=1., top_db=80.)
    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=13)[1:]
    pitch, voiced, probability = librosa.pyin(
        value, fmin=65, fmax=500, sr=16000, frame_length=1024, hop_length=320,
        resolution=.2, n_thresholds=50, fill_na=np.nan)
    rms = librosa.feature.rms(y=value, frame_length=1024, hop_length=320)[0]
    n = min(log_mel.shape[1], len(pitch), len(rms))
    return {'log_mel': log_mel[:, :n], 'mfcc': mfcc[:, :n], 'pitch': pitch[:n],
            'voiced': voiced[:n], 'voicing_probability': probability[:n], 'rms': rms[:n],
            'times': np.arange(n) * .02}


def compare_contours(reference, candidate, *, patch_index=0):
    """Time-align content before measuring spectral/pitch/voicing differences."""
    import librosa
    constrained = True
    try:
        _, path = librosa.sequence.dtw(X=reference['mfcc'], Y=candidate['mfcc'],
                                       metric='euclidean', global_constraints=True, band_rad=.25)
    except librosa.util.exceptions.ParameterError:
        # Preserve very different-duration candidates while flagging that the
        # weaker alignment may hide temporal errors; never turn this into Pass.
        constrained = False
        _, path = librosa.sequence.dtw(X=reference['mfcc'], Y=candidate['mfcc'], metric='euclidean')
    path = path[::-1]
    ri, ci = path[:, 0], path[:, 1]
    error = np.sqrt(np.mean((reference['log_mel'][:, ri] - candidate['log_mel'][:, ci]) ** 2, axis=0))
    active = reference['rms'][ri] > max(float(reference['rms'].max()) * .03, 1e-6)
    confident = (reference['voiced'][ri] & candidate['voiced'][ci]
                 & (reference['voicing_probability'][ri] >= .8)
                 & (candidate['voicing_probability'][ci] >= .8))
    pitch_error = np.abs(12 * np.log2(candidate['pitch'][ci][confident] / reference['pitch'][ri][confident]))
    ending = reference['times'][ri] >= max(0., float(reference['times'][-1]) - .4)
    target = ((reference['times'][ri] >= max(0., .16 * patch_index - .16))
              & (reference['times'][ri] <= .16 * (patch_index + 2)))
    return {'aligned_log_mel_rmse_db': float(np.mean(error)),
            'aligned_active_log_mel_rmse_db': float(np.mean(error[active])) if active.any() else None,
            'aligned_ending_400ms_log_mel_rmse_db': float(np.mean(error[ending])) if ending.any() else None,
            'aligned_target_context_log_mel_rmse_db': float(np.mean(error[target])) if target.any() else None,
            'aligned_pitch_error_semitones_median': float(np.median(pitch_error)) if len(pitch_error) else None,
            'aligned_pitch_error_semitones_p95': float(np.quantile(pitch_error, .95)) if len(pitch_error) else None,
            'aligned_voicing_disagreement_fraction': float(np.mean(reference['voiced'][ri] != candidate['voiced'][ci])),
            'confident_paired_pitch_steps': int(confident.sum()),
            'alignment_steps': len(path),
            'constrained_alignment': constrained,
            'scope': 'Post-generation difference diagnostics; no listening verdict or automatic quality threshold'}
