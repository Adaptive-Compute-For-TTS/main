"""Index historical sweeps and patch candidates without transferring labels between them."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from generate_patch_pilot import HERE, file_sha
from training.pilot import dump_jsonl, load_jsonl


ARCHIVE_REF = 'Adaptive-Compute-For-TTS/watai_exp@1ef680cf2240f9ed2fa43c5fa3d1189da4ee3433'
EVAL_REF = 'Adaptive-Compute-For-TTS/main@641d3eb56a8176d34e18609151e83ae138f8a779'
PATCH_REF = 'Adaptive-Compute-For-TTS/main@dd8dfd4c12689e32aae3cf95be51ba92684d7052'
FLAGS = 'experiments/clean_samples/wav_flags.csv'
ARCHIVE_ASR = 'experiments/clean_samples/asr_scores.csv'
REQUEST_LABELS = 'quality-evals/labels/results/nfe_benchmark_xvector/clip_labels.csv'
SPEAKER_SCORES = 'quality-evals/speaker_sim/results/watai_exp/clips.csv'
PATCH_SNAPSHOTS = ('2026-11-30_csv10', '2026-11-30_focused2')
HELDOUT_PROMPTS = HERE / 'configs/adaptive_dataset_heldout_prompts_v1.json'
FULL_SWEEP_RUNS = {
    'nfe_54_prompts_v1_full_part_0': 'orig_3090',
    'nfe_54_prompts_v1_full_part_1': 'orig_3090',
    'nfe_54_prompts_v1_full_xvector_part_0': 'xvector_4090',
    'nfe_54_prompts_v1_full_xvector_part_1': 'xvector_4090',
}


def csv_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def index(rows, key):
    result = {}
    for row in rows:
        identifier = key(row)
        if identifier in result:
            raise ValueError(f'Duplicate input key: {identifier}')
        result[identifier] = row
    return result


def source(repository, path):
    return f'{repository}:{path}'


def num(value):
    return float(value) if value else None


def historical_rows(root, request_labels, speaker_scores):
    flags = csv_rows(root / FLAGS)
    asr = index(csv_rows(root / ARCHIVE_ASR), lambda row: row['local_path'])
    eval_key = lambda row: (row['run_id'], row['prompt_id'], int(row['nfe']))
    labels = index(csv_rows(request_labels), eval_key)
    similarities = index(csv_rows(speaker_scores), eval_key)
    sweep_rows = {}
    for run in sorted({row['run'] for row in flags}):
        path = root / 'experiments/nfe_benchmark_runs' / run / 'results.csv'
        sweep_rows[run] = index(csv_rows(path),
                                lambda row: (row['prompt_id'], int(row['NFE']), int(row['repeat'])))
    for flag in flags:
        run, prompt_id, nfe, repeat = flag['run'], flag['prompt_id'], int(flag['NFE']), int(flag['repeat'])
        archived = sweep_rows[run].pop((prompt_id, nfe, repeat))
        if Path(archived['output_path']).name != Path(flag['local_path']).name:
            raise ValueError(f'Archive evidence refers to different WAVs for {run}/{prompt_id}/{nfe}/{repeat}')
        evaluations = {}
        if score := asr.pop(flag['local_path'], None):
            evaluations['archive_asr'] = {
                'wer': num(score['WER']), 'cer': num(score['CER']), 'model': score['asr_model'],
                'source': source(ARCHIVE_REF, ARCHIVE_ASR),
            }
        key = (FULL_SWEEP_RUNS.get(run), prompt_id, nfe)
        if score := similarities.pop(key, None):
            evaluations['speaker_similarity'] = {
                'sim_ref': num(score['sim_ref']), 'source': source(EVAL_REF, SPEAKER_SCORES),
            }
        if label := labels.pop(key, None):
            evaluations['utterance_label'] = {
                'quality_pass': {'True': True, 'False': False, '': None}[label['quality_pass']],
                'protocol': label['label_protocol'], 'reason': label['label_reason'],
                'source': source(EVAL_REF, REQUEST_LABELS),
            }
        yield {
            'sample_id': f'archive/{run}/{prompt_id}/{nfe}/{repeat}',
            'prediction_unit': 'utterance', 'prompt_id': prompt_id,
            'seed': int(archived['seed']), 'speaker_id': 'archive-abhi1' if run in FULL_SWEEP_RUNS else None,
            'nfe': nfe, 'repeat': repeat, 'conditioning': flag['conditioning'],
            'checkpoint': archived['model'], 'max_generate_length': int(archived['max_generate_length']),
            'audio': source(ARCHIVE_REF, flag['local_path']), 'audio_available': (root / flag['local_path']).is_file(),
            'audio_status': flag['status'], 'split': 'development_archive',
            'evaluations': evaluations, 'eligible_for_patch_training': False,
        }
    if asr or labels or similarities or any(sweep_rows.values()):
        raise ValueError('Some historical audio or evaluations did not join to the archive')


def prior_patch_rows():
    for snapshot in PATCH_SNAPSHOTS:
        path = HERE / 'datasets/patch_pilot_v1/review_updates' / snapshot / 'observations.training_v2.jsonl'
        relative = path.relative_to(HERE.parent).as_posix()
        for row in load_jsonl(path):
            yield {
                'sample_id': f"patch/{row['comparison_id']}/{row['nfe']}",
                'prediction_unit': 'patch', 'comparison_id': row['comparison_id'],
                **{key: row[key] for key in ('prompt_id', 'prompt_family_id', 'seed', 'speaker_id',
                                          'patch_index', 'nfe', 'matched_context', 'candidate_audio_sha256')},
                'speaker_reference_sha256': row['generation_config']['ref_audio_sha256'],
                'checkpoint': row['checkpoint_id'], 'max_generate_length': row['candidate_max_generate_length'],
                'audio': row['candidate_audio_path'], 'audio_available': None,
                'audio_status': 'prior_patch_snapshot', 'split': 'development_archive',
                'evaluations': {'prior_patch_review': {
                    'quality_pass': row['quality_pass'], 'protocol': row['label_protocol'],
                    'reason': row.get('label_reason'), 'source': source(PATCH_REF, relative),
                }},
                'eligible_for_patch_training': False,
            }


def new_patch_rows(manifest, evidence_paths, source_dir):
    evidence = {name: index(load_jsonl(path), lambda row: (row['comparison_id'], row['nfe']))
                for name, path in evidence_paths.items()}
    for row in load_jsonl(manifest):
        comparison = row.get('comparison_id')
        status = row['status']
        evaluation = {}
        for name, checks in evidence.items():
            if check := checks.pop((comparison, row['nfe']), None):
                if (check['candidate_audio_sha256'] != row.get('candidate_audio_sha256')
                        or check.get('speaker_reference_sha256', row.get('speaker_reference_sha256'))
                        != row.get('speaker_reference_sha256')):
                    raise ValueError(f'{name} evidence does not belong to {comparison} NFE {row["nfe"]}')
                evaluation[name] = {**check, 'source': f'{source_dir}/{evidence_paths[name].name}'}
        if row.get('evaluation_path'):
            evaluation['candidate_quality'] = {
                'quality_pass': row.get('quality_pass'), 'protocol': row.get('label_protocol'),
                'source': row['evaluation_path'], 'metrics': row.get('candidate_quality'),
            }
        planned_id = f"planned/{row['prompt_id']}/{row['speaker_id']}/{row['seed']}/{row['target_ordinal']}"
        yield {
            'sample_id': f"patch/{comparison or planned_id}/{row['nfe']}",
            'prediction_unit': 'patch', **row,
            'collection_root': source_dir,
            'audio': row.get('candidate_audio_path'), 'audio_available': status != 'missing_audio',
            'audio_status': status, 'evaluations': evaluation,
            'eligible_for_patch_training': status in ('pass', 'fail') and row.get('quality_team_protocol_approved') is True,
        }
    if any(evidence.values()):
        raise ValueError('Some evaluation rows did not join to the new patch manifest')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', type=Path, required=True)
    parser.add_argument('--request-labels', type=Path, required=True)
    parser.add_argument('--speaker-scores', type=Path, required=True)
    parser.add_argument('--new-patch-manifest', type=Path)
    parser.add_argument('--wav-checks', type=Path)
    parser.add_argument('--asr-screening', type=Path)
    parser.add_argument('--speaker-screening', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    evidence = {label: path for label, path in {
        'wav_validation': args.wav_checks,
        'asr_screening': args.asr_screening,
        'speaker_screening': args.speaker_screening,
    }.items() if path is not None}
    if evidence and not args.new_patch_manifest:
        parser.error('New evaluation evidence must be linked to --new-patch-manifest')
    legacy = list(historical_rows(args.archive_root, args.request_labels, args.speaker_scores))
    prior = list(prior_patch_rows())
    new = list(new_patch_rows(
        args.new_patch_manifest, evidence,
        Path(os.path.relpath(args.new_patch_manifest.parent, args.out_dir)).as_posix(),
    )) if args.new_patch_manifest else []
    rows = [*legacy, *prior, *new]
    index(rows, lambda row: row['sample_id'])
    heldout = json.loads(HELDOUT_PROMPTS.read_text(encoding='utf-8'))
    observed_families = {row.get('prompt_family_id', row['prompt_id']) for row in rows}
    if observed_families.intersection(row['prompt_family_id'] for row in heldout):
        raise ValueError('Reserved prompts now have observations. Publish a new inventory version for them.')
    output = args.out_dir / 'inventory.v1.jsonl'
    dump_jsonl(output, rows)
    summary = {
        'inventory_version': 'adaptive-dataset-inventory-v1',
        'inventory_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'sources': {
            'archive': ARCHIVE_REF, 'archive_flag_sha256': file_sha(args.archive_root / FLAGS),
            'evaluation': EVAL_REF, 'request_label_sha256': file_sha(args.request_labels),
            'speaker_score_sha256': file_sha(args.speaker_scores), 'prior_patch': PATCH_REF,
            'new_patch_manifest_sha256': file_sha(args.new_patch_manifest),
            'new_patch_evidence_sha256': {label: file_sha(path) for label, path in evidence.items()},
        },
        'rows': len(rows),
        'archive_audio_available': sum(row['audio_available'] for row in legacy),
        'archive_utterance_by_status': dict(Counter(row['audio_status'] for row in legacy)),
        'archive_evaluation_coverage': dict(Counter(key for row in legacy for key in row['evaluations'])),
        'prior_patch_rows': len(prior),
        'prior_patch_outcomes': dict(Counter(
            str(row['evaluations']['prior_patch_review']['quality_pass']).lower() for row in prior
        )),
        'prior_patch_candidates_with_explicit_speaker': sum(bool(row['speaker_reference_sha256']) for row in prior),
        'new_patch_by_status': dict(Counter(row['audio_status'] for row in new)),
        'new_patch_by_split': dict(Counter(row['split'] for row in new)),
        'reserved_uncollected_prompt_families': dict(Counter(row['split'] for row in heldout)),
        'heldout_prompt_manifest_sha256': file_sha(HELDOUT_PROMPTS),
        'new_patch_evaluation_coverage': dict(Counter(key for row in new for key in row['evaluations'])),
        'new_patch_signal_flags': dict(Counter(
            flag for row in new for flag in row['evaluations'].get('wav_validation', {}).get('flags', [])
        )),
        'new_patch_by_speaker': {speaker: dict(Counter(
            row['audio_status'] for row in new if row['speaker_id'] == speaker
        )) for speaker in sorted({row['speaker_id'] for row in new})},
        'eligible_for_patch_training': sum(bool(row['eligible_for_patch_training']) for row in rows),
    }
    coverage = {}
    for row in [*prior, *new]:
        key = (row['prompt_id'], row['seed'], row['speaker_id'], bool(row['speaker_reference_sha256']))
        if row['audio_available'] is not False:
            coverage.setdefault(key, set()).add(row['nfe'])
    summary['patch_coverage_by_prompt_seed_speaker'] = [
        {'prompt_id': prompt, 'seed': seed, 'speaker_id': speaker, 'explicit_reference': explicit,
         'observed_budgets': sorted(budgets)}
        for (prompt, seed, speaker, explicit), budgets in sorted(coverage.items())
    ]
    report = args.out_dir / 'coverage.v1.json'
    report.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
