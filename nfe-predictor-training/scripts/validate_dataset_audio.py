"""Verify copied patch audio against its manifest and run the team's WAV checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.pilot import dump_jsonl, load_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    root = args.manifest.resolve().parent
    from wav_validation import validate_wav

    evidence = []
    audio_checks = {}
    for row in load_jsonl(args.manifest):
        if row['status'] == 'missing_audio':
            continue
        path = (root / row['candidate_audio_path']).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f'Audio path escapes collection: {path}')
        if path not in audio_checks:
            trace = json.loads(path.with_name('trace.json').read_text(encoding='utf-8'))
            audio, rate = sf.read(path, dtype='float32')
            digest = hashlib.sha256(audio.tobytes()).hexdigest()
            if audio.ndim != 1 or rate != trace['sample_rate'] or digest != trace['audio_sha256']:
                raise ValueError(f'Audio does not match saved trace: {path}')
            audio_checks[path] = (digest, validate_wav(
                path, num_patches=trace['num_patches'], max_generate_length=trace['max_generate_length']))
        digest, checks = audio_checks[path]
        if digest != row['candidate_audio_sha256']:
            raise ValueError(f'Audio does not match saved manifest: {path}')
        evidence.append({
            'comparison_id': row['comparison_id'], 'nfe': row['nfe'],
            'candidate_audio_sha256': digest, 'ok': checks['ok'],
            'signal_ok': checks['signal_ok'], 'flags': checks['flags'],
            'checks': checks['checks'], 'validation_version': checks['version'],
        })
    output = root / 'wav_checks.jsonl'
    dump_jsonl(output, evidence)
    print(f'Checked {len(evidence)} candidates using {len(audio_checks)} WAVs -> {output}')


if __name__ == '__main__':
    main()
