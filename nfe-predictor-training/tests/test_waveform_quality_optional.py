"""Optional pYIN/DTW integration tests; use the separate quality environment."""
import numpy as np
import pytest

pytest.importorskip('librosa', reason='optional audio-quality audit environment')
from quality_audit.waveform import compare_contours, contour_features


def test_pitch_tracks_known_tone_and_identity_pair_has_zero_distance():
    sr = 16000
    audio = (.1 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr)).astype(np.float32)
    contours = contour_features(audio, sr)
    confident = contours['voiced'] & (contours['voicing_probability'] >= .8)
    assert confident.sum() > 10
    assert np.median(contours['pitch'][confident]) == pytest.approx(200, abs=3)
    paired = compare_contours(contours, contours)
    assert paired['aligned_log_mel_rmse_db'] == pytest.approx(0, abs=1e-8)
    assert paired['aligned_pitch_error_semitones_median'] == pytest.approx(0, abs=1e-8)
    assert paired['aligned_voicing_disagreement_fraction'] == 0
