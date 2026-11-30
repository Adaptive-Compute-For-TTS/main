"""Pinned, unmodified NISQA inference for offline research evaluation only.

TTS naturalness is the in-domain score. Multidimensional NISQA was trained on
transmitted speech, so its distortion scores are auxiliary domain-shifted evidence.
Weights are CC BY-NC-SA 4.0; they are not bundled with the NFE predictor.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

REVISION = 'fe84f0f252abec382b24367d5b22498a7ce34dbb'
CODE_SHA256 = {
    'nisqa/NISQA_model.py': '8f0addde02bb009ea4b890fa73df0e00263dd21a44f7c4ad6cee1efa84854dd0',
    'nisqa/NISQA_lib.py': 'f3ace1c00e21ae06e5d0fed9710f4e988c13685b2316a3b3ded46607fb25b71e',
}
WEIGHT_SHA256 = {'nisqa_tts.tar': 'c556a954cd9536360b4fe6f524ad432816509cd22f436f345b281a7851360656',
                 'nisqa.tar': '7ec4cf937514dd3f8860b21e66fabd8ca87a168572675ef8d979c4c4ad2e805c'}


def score_files(paths, source, output, *, threads=6, batch_size=4):
    import torch
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new NISQA output directory')
    for relative, digest in CODE_SHA256.items():
        if hashlib.sha256((source / relative).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != digest:
            raise ValueError('NISQA source hash mismatch: ' + relative)
    for filename, digest in WEIGHT_SHA256.items():
        if hashlib.sha256((source / 'weights' / filename).read_bytes()).hexdigest() != digest:
            raise ValueError('NISQA weight hash mismatch: ' + filename)
    paths = sorted({str(Path(p).resolve()) for p in paths})
    if not paths or not all(Path(p).is_file() for p in paths):
        raise ValueError('Existing audio files are required')
    input_hashes = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
    output.mkdir(parents=True)
    inputs = output / 'input_files.csv'
    with inputs.open('w', encoding='utf-8', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['filepath'])
        writer.writerows([[p] for p in paths])
    sys.path.insert(0, str(source))
    from nisqa.NISQA_model import nisqaModel
    torch.set_num_threads(threads)
    merged = {p: {} for p in paths}
    elapsed = {}
    for name, filename in (('tts_naturalness', 'nisqa_tts.tar'), ('transmitted_speech_dimensions', 'nisqa.tar')):
        directory = output / name
        directory.mkdir()
        args = {'mode': 'predict_csv', 'pretrained_model': str(source / 'weights' / filename),
                'csv_file': str(inputs), 'csv_deg': 'filepath', 'data_dir': '',
                'output_dir': str(directory), 'tr_bs_val': batch_size, 'tr_num_workers': 0,
                'ms_channel': None, 'tr_device': 'cpu', 'tr_parallel': False}
        print(f'Scoring {len(paths)} original WAVs: {name}', flush=True)
        start = time.perf_counter()
        with (directory / 'upstream_stdout.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(log):
            model = nisqaModel(args)
            with torch.inference_mode():
                frame = model.predict()
        elapsed[name] = time.perf_counter() - start
        for record in frame.to_dict(orient='records'):
            path = str(Path(record['filepath']).resolve())
            for column, value in record.items():
                if column.endswith('_pred'):
                    merged[path][name + ':' + column] = float(value)
        print(f'Completed {name} in {elapsed[name]:.1f}s', flush=True)
    for path, digest in input_hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError('Input audio changed during NISQA inference')
    report = {'source_revision': REVISION, 'code_sha256_lf_normalized': CODE_SHA256,
              'weights_sha256': WEIGHT_SHA256, 'code_license': 'MIT', 'weights_license': 'CC-BY-NC-SA-4.0',
              'device': 'cpu', 'threads': threads, 'batch_size': batch_size,
              'unique_wavs': len(paths), 'elapsed_s': elapsed, 'input_wav_file_sha256': input_hashes,
              'human_listening_performed': False, 'training_labels_changed': 0,
              'domain_note': 'NISQA-TTS is synthetic-speech naturalness; NISQA dimensions are auxiliary transmitted-speech evidence.',
              'scores': merged}
    (output / 'scores.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--audio-root', type=Path, required=True)
    parser.add_argument('--nisqa-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in args.observations.read_text(encoding='utf-8').splitlines() if line.strip()]
    audio_root = args.audio_root.resolve()
    paths = [(audio_root / r[side + '_audio_path']).resolve() for r in rows for side in ('candidate', 'reference')]
    if not all(p.is_relative_to(audio_root) for p in paths):
        raise ValueError('Audio paths must remain in the review package')
    score_files(paths, args.nisqa_source, args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
