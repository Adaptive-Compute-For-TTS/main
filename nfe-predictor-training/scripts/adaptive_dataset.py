"""Plan, collect and report a versioned dataset of matched patch interventions."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from generate_patch_pilot import HERE, PROMPTS_DEFAULT, execution_settings, file_sha, load_prompts
from training.pilot import PilotPlan, dump_jsonl, load_jsonl, select_patch_indices, stable_hash


def write_config(path, payload):
    """Bind a dataset directory to its plan, or accept an identical rerun."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != payload:
            raise ValueError(f'{path} already belongs to a different dataset plan')
        return
    with NamedTemporaryFile(dir=path.parent, encoding='utf-8', mode='w', delete=False) as temp:
        temp.write(json.dumps(payload, indent=2) + '\n')
    Path(temp.name).replace(path)


def load_plan(config_path, prompts_path):
    config = json.loads(config_path.read_text(encoding='utf-8'))
    speaker_hashes = config['speakers']
    if not speaker_hashes or len(set(speaker_hashes.values())) != len(speaker_hashes):
        raise ValueError('Speaker IDs must have distinct reference recordings')
    for name, digest in speaker_hashes.items():
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', name) or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError(f'Invalid speaker ID or reference hash: {name}')
    prompts = load_prompts(prompts_path, tuple(config['prompt_splits']))
    family_splits = {}
    text_splits = {}
    for prompt in prompts:
        prompt['prompt_family_id'] = prompt.get('prompt_family_id', prompt['id'])
        family, split = prompt['prompt_family_id'], config['prompt_splits'][prompt['id']]
        text = ' '.join(prompt['text'].casefold().split())
        if (split not in ('train', 'val', 'test')
                or prompt.get('split', split) != split
                or family_splits.setdefault(family, split) != split
                or text_splits.setdefault(text, split) != split):
            raise ValueError(f'Invalid or conflicting split assignment for {family}')
    PilotPlan(tuple(config['prompt_splits']), tuple(config['seeds']), tuple(config['budgets']),
              config['reference_nfe'], next(iter(speaker_hashes)), config['target_patches'])
    if not re.fullmatch(r'[^@]+@[0-9a-f]{40}', config['checkpoint_id']):
        raise ValueError('Expected a pinned model checkpoint')
    return config, prompts, family_splits


def shard_name(speaker, seed):
    return f'{speaker}-seed-{seed}'


def collect(args, config):
    """Run the existing collector in each selected speaker/seed directory."""
    references = {}
    for entry in args.speaker:
        name, sep, path = entry.partition('=')
        ref = Path(path).expanduser().resolve()
        if (not sep or name not in config['speakers'] or name in references
                or not ref.is_file() or file_sha(ref) != config['speakers'][name]):
            raise ValueError(f'Invalid, duplicate, or mismatched speaker reference: {name}')
        references[name] = ref
    shards = {(speaker, seed) for speaker in config['speakers'] for seed in config['seeds']}
    available = {f'{speaker}:{seed}': (speaker, seed) for speaker, seed in shards}
    if args.shard and not set(args.shard) <= available.keys():
        raise ValueError(f'Unknown shard. Available: {", ".join(sorted(available))}')
    selected = {available[key] for key in args.shard} if args.shard else shards
    missing = sorted({speaker for speaker, _ in selected} - references.keys())
    if missing:
        raise ValueError(f'Provide --speaker NAME=PATH for: {", ".join(missing)}')
    precision = execution_settings(args.device, args.precision, args.cpu_threads)
    write_config(args.out_dir / 'collection_runtime.json', {
        'device': args.device, 'precision': precision,
        'cpu_threads': args.cpu_threads if args.device == 'cpu' else None,
    })
    checkpoint = config['checkpoint_id']
    for speaker, seed in sorted(selected):
        directory = args.out_dir / 'shards' / shard_name(speaker, seed)
        shard_config = directory / 'pilot.json'
        write_config(shard_config, {
            'schema_version': 'patch-nfe-v1',
            'prompt_ids': list(config['prompt_splits']),
            'seeds': [seed],
            'budgets': config['budgets'],
            'reference_nfe': config['reference_nfe'],
            'speaker_id': speaker,
            'target_patches': config['target_patches'],
        })
        command = [
            sys.executable, '-u', str(HERE / 'scripts' / 'generate_patch_pilot.py'),
            '--config', str(shard_config), '--prompts', str(args.out_dir / 'prompts.json'),
            '--out-dir', str(directory), '--model', checkpoint.split('@')[0],
            '--checkpoint-id', checkpoint, '--ref-audio', str(references[speaker]),
            '--device', args.device, '--cpu-threads', str(args.cpu_threads),
            '--precision', precision, '--max-generate-length', str(config['max_generate_length']),
            '--capture-state',
        ]
        subprocess.run(command, check=True)


def index_rows(path, key):
    records = {}
    if path.is_file():
        for row in load_jsonl(path):
            identity = key(row)
            if identity in records:
                raise ValueError(f'Duplicate observation {identity} in {path}')
            records[identity] = row
    return records


def evidence_key(row):
    return row['comparison_id'], row['nfe']


def coverage_row(root, planned, observation, observation_file, score, score_file):
    if observation is None:
        return {**planned, 'status': 'missing_audio'}
    result = {**planned, **{key: observation[key] for key in (
        'comparison_id', 'experiment_id', 'patch_index', 'matched_context',
        'anchor_state_hash', 'noise_hash', 'prepatch_llm_hidden_hash',
        'candidate_audio_sha256', 'reference_audio_sha256',
    )}}
    result['observation_path'] = observation_file.relative_to(root).as_posix()
    for key in ('candidate_audio_path', 'reference_audio_path'):
        result[key] = Path(observation[key]).resolve().relative_to(root).as_posix()
    reference_dir = root / result['reference_audio_path']
    result['reference_state_artifacts'] = {
        (reference_dir.parent / name).relative_to(root).as_posix(): digest
        for name, digest in observation.get('reference_state_artifacts', {}).items()
    }
    required = [result['candidate_audio_path'], result['reference_audio_path']]
    status = 'generated_unreviewed'
    if not all((root / name).is_file() for name in required):
        status = 'missing_audio'
    elif not observation['matched_context']:
        status = 'unmatched_context'
    elif not result['reference_state_artifacts'] or not all(
        (root / name).is_file() for name in result['reference_state_artifacts']
    ):
        status = 'missing_state'
    if score is not None:
        if any(score.get(key) != observation.get(key) for key in (
            'experiment_id', 'candidate_audio_sha256', 'reference_audio_sha256',
        )):
            raise ValueError(f'Evaluation provenance changed for {evidence_key(observation)}')
        result.update(evaluation_path=score_file.relative_to(root).as_posix(),
                      quality_pass=score['quality_pass'], label_protocol=score.get('label_protocol'),
                      label_reason=score.get('label_reason'),
                      quality_team_protocol_approved=score.get('quality_team_protocol_approved', False),
                      candidate_quality=score.get('candidate_quality'))
        if status == 'generated_unreviewed' and score['quality_pass'] is not None:
            status = 'pass' if score['quality_pass'] else 'fail'
    return {**result, 'status': status}


def report(root, config, prompts):
    rows = []
    contexts_short_of_targets = 0
    for speaker, speaker_hash in config['speakers'].items():
        for seed in config['seeds']:
            shard = root / 'shards' / shard_name(speaker, seed)
            observation_file = shard / 'observations.unscored.jsonl'
            observations = index_rows(observation_file,
                                      lambda row: (row['prompt_id'], row['patch_index'], row['nfe']))
            score_files = [shard / f'observations.{name}.jsonl' for name in ('provisional', 'training_v2')]
            scores = {}
            for score_file in score_files:
                scores.update({key: (value, score_file) for key, value in index_rows(score_file, evidence_key).items()})
            for prompt in prompts:
                base = {'prompt_id': prompt['id'], 'prompt_family_id': prompt['prompt_family_id'],
                        'split': config['prompt_splits'][prompt['id']], 'speaker_id': speaker,
                        'speaker_reference_sha256': speaker_hash, 'seed': seed}
                trace = shard / prompt['id'] / f'seed_{seed}' / 'reference' / 'trace.json'
                targets = [None] * config['target_patches']
                if trace.is_file():
                    patches = json.loads(trace.read_text(encoding='utf-8'))['num_patches']
                    targets = select_patch_indices(patches, config['target_patches'])
                    contexts_short_of_targets += config['target_patches'] - len(targets)
                for ordinal, patch_index in enumerate(targets):
                    for nfe in config['budgets']:
                        row = observations.pop((prompt['id'], patch_index, nfe), None)
                        planned = {**base, 'target_ordinal': ordinal, 'patch_index': patch_index, 'nfe': nfe}
                        score, path = scores.pop(evidence_key(row), (None, None)) if row else (None, None)
                        rows.append(coverage_row(root, planned, row, observation_file, score, path))
            if observations or scores:
                raise ValueError(f'Unplanned observations or unlinked scores in {shard}')
    manifest = root / 'candidate_manifest.jsonl'
    dump_jsonl(manifest, rows)
    summary = {'dataset_id': config['dataset_id'], 'candidate_rows': len(rows),
               'candidate_manifest_sha256': file_sha(manifest),
               'unavailable_target_positions': contexts_short_of_targets,
               'by_status': dict(Counter(row['status'] for row in rows)),
               'by_shard': {
                   shard_name(speaker, seed): dict(Counter(
                       row['status'] for row in rows if (row['speaker_id'], row['seed']) == (speaker, seed)
                   )) for speaker in config['speakers'] for seed in config['seeds']
               }}
    target = root / 'coverage.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    temp.replace(target)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'collect', 'report'))
    parser.add_argument('--config', type=Path, default=HERE / 'configs' / 'adaptive_dataset_smoke_v1.json')
    parser.add_argument('--prompts', type=Path, default=PROMPTS_DEFAULT)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--speaker', action='append', default=[], metavar='NAME=PATH')
    parser.add_argument('--shard', action='append', metavar='SPEAKER:SEED')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--precision')
    parser.add_argument('--cpu-threads', type=int, default=1)
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    config, prompts, family_splits = load_plan(args.config, args.prompts)
    write_config(args.out_dir / 'dataset_plan.json', {
        'schema_version': 'adaptive-patch-collection-v1',
        'config': config, 'prompt_manifest_hash': stable_hash(prompts), 'family_splits': family_splits,
    })
    write_config(args.out_dir / 'prompts.json', prompts)
    if args.action == 'collect':
        collect(args, config)
    else:
        report(args.out_dir, config, prompts)


if __name__ == '__main__':
    main()
