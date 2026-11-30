"""Real pinned scorer inference on a synthetic fixture, never a quality label."""
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from quality_audit.nisqa import score_files

SOURCE = os.environ.get('NFE_NISQA_DIR')


@pytest.mark.skipif(not SOURCE, reason='optional pinned NISQA evaluation checkout')
def test_offline_pretrained_scorers_preserve_input_and_do_not_create_labels(tmp_path):
    pytest.importorskip('librosa')
    sr = 48000
    tone = (.05 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr)).astype(np.float32)
    path = tmp_path / 'synthetic-tone.wav'
    sf.write(path, tone, sr, subtype='FLOAT')
    report = score_files([path], Path(SOURCE), tmp_path / 'scores', threads=2, batch_size=1)
    assert report['unique_wavs'] == 1 and report['training_labels_changed'] == 0
    assert not report['human_listening_performed']
    scores = report['scores'][str(path.resolve())]
    assert len(scores) == 6 and all(np.isfinite(v) for v in scores.values())
    assert not any('pass' in key for key in scores)
    assert str(path.resolve()) in report['input_wav_file_sha256']
