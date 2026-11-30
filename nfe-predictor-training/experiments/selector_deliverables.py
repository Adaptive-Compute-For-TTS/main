"""Extensive frozen-selector evaluation with coverage-aware quality/cost accounting.

Runs on the existing pilot: threshold sensitivity, fixed-budget controls,
automatic acoustic differences, training overlap and optional development folds.
No score becomes a new label and no threshold is selected from these results.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from features import FEATURE_NAMES, extract_features
from training.predictor_bundle import PredictorBundle, choose_nfe
from training.targets import read_observations, build_targets

PROJECT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_index(path):
    rows = [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
    indexed = {(r['comparison_id'], r['nfe']): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError('Duplicate observation/context key')
    return indexed


def target_audit(examples):
    passing_minima = Counter()
    useful_raise_contexts = 0
    failure_contexts = 0
    for e in examples:
        passing = [b for i, b in enumerate(e.budgets) if e.mask[i] and e.targets[i]]
        if passing:
            passing_minima[min(passing)] += 1
        failure_contexts += any(m and not y for y, m in zip(e.targets, e.mask))
        low = e.budgets.index(4)
        useful_raise_contexts += bool(e.mask[low] and not e.targets[low] and passing)
    return {'minimum_observed_passing_nfe_counts': {str(k): v for k, v in sorted(passing_minima.items())},
            'contexts_with_any_reviewed_failure': failure_contexts,
            'contexts_where_4_fails_and_higher_budget_passes': useful_raise_contexts,
            'meaning': 'Observed minima only; unknown budgets are not assumed passing or failing'}


def summarize_decisions(decisions):
    known = [d for d in decisions if d['quality_pass'] is not None]
    failed = sum(d['quality_pass'] is False for d in known)
    unknown = len(decisions) - len(known)
    reference_cost = sum(d['reference_emitted_nfe'] for d in decisions)
    selected_cost = sum(d['selected_emitted_nfe'] for d in decisions)
    acoustic = [d for d in decisions if d['reference_screen_usable']]
    changed = [d for d in acoustic if d['nfe'] != 32]

    def mean(items, key):
        values = [d[key] for d in items if d.get(key) is not None]
        return float(np.mean(values)) if values else None

    return {'comparisons': len(decisions), 'known_pass': len(known) - failed, 'known_fail': failed,
            'unknown': unknown, 'label_coverage': len(known) / len(decisions),
            'failure_rate_among_reviewed': failed / len(known) if known else None,
            'possible_full_cohort_failure_rate_bounds': [failed / len(decisions), (failed + unknown) / len(decisions)],
            'bounds_are_not_confidence_intervals': True,
            'known_outcomes_outside_training_comparisons': sum(not d['seen_in_training'] for d in known),
            'known_outcomes_outside_training_families': sum(not d['seen_family_in_training'] for d in known),
            'paired_with_reviewed_reference': sum(d['fixed_32_quality_pass'] is not None for d in known),
            'nfe_counts': {str(k): v for k, v in sorted(Counter(d['nfe'] for d in decisions).items())},
            'reference_emitted_nfe': reference_cost, 'selected_emitted_nfe': selected_cost,
            'isolated_intervention_nfe_saved_fraction': 1 - selected_cost / reference_cost,
            'mean_target_nfe': float(np.mean([d['nfe'] for d in decisions])),
            'usable_reference_acoustic_pairs': len(acoustic), 'changed_usable_reference_pairs': len(changed),
            'mean_tts_naturalness_delta_candidate_minus_reference': mean(acoustic, 'tts_naturalness_delta'),
            'mean_tts_naturalness_delta_changed_only': mean(changed, 'tts_naturalness_delta'),
            'mean_auxiliary_quality_delta': mean(acoustic, 'auxiliary_quality_delta'),
            'mean_aligned_log_mel_error_db': mean(acoustic, 'log_mel_error_db'),
            'mean_wer_delta': mean(acoustic, 'wer_delta')}


def _decision(e, selected, outcomes, costs, acoustic, training_ids, training_families):
    cid, budget = e.comparison_id, selected['nfe']
    cost, quality = costs[(cid, budget)], acoustic[(cid, budget)]
    return {**selected, 'comparison_id': cid, 'prompt_id': e.prompt_id,
            'prompt_family_id': e.prompt_family_id, 'patch_index': e.patch_index,
            'quality_pass': outcomes[(cid, budget)], 'fixed_32_quality_pass': outcomes[(cid, 32)],
            'seen_in_training': cid in training_ids, 'seen_family_in_training': e.prompt_family_id in training_families,
            'reference_emitted_nfe': cost['reference_emitted_nfe'], 'selected_emitted_nfe': cost['candidate_emitted_nfe'],
            'reference_screen_usable': quality['reference_intelligibility_screen_usable'],
            'tts_naturalness_delta': quality['candidate_scores']['tts_naturalness:mos_pred'] - quality['reference_scores']['tts_naturalness:mos_pred'],
            'auxiliary_quality_delta': quality['candidate_scores']['transmitted_speech_dimensions:mos_pred'] - quality['reference_scores']['transmitted_speech_dimensions:mos_pred'],
            'log_mel_error_db': quality['diagnostics']['aligned_log_mel_rmse_db'],
            'wer_delta': quality.get('wer_delta')}


def run(bundle, observations, cost_records, acoustic_records, output, *, development_root=None):
    bundle, observations, output = Path(bundle), Path(observations), Path(output)
    if output.exists():
        raise ValueError('Use a new evaluation output directory')
    model = PredictorBundle(bundle)
    rows = read_observations(observations)
    examples = build_targets(rows)
    outcomes = {(r['comparison_id'], r['nfe']): r['quality_pass'] for r in rows}
    costs, acoustic = read_index(cost_records), read_index(acoustic_records)
    if set(outcomes) != set(costs) or set(outcomes) != set(acoustic):
        raise ValueError('Pilot quality/cost records must match all observation keys')
    for r in rows:
        acoustic[(r['comparison_id'], r['nfe'])]['wer_delta'] = r['candidate_quality']['wer'] - r['reference_quality']['wer']
    prep = json.loads((bundle / 'preprocessing.json').read_text(encoding='utf-8'))
    fit_ids, families = set(prep['fit_comparison_ids']), set(model.metadata['train_families'])
    scores = {e.comparison_id: model.score(e.text, e.patch_index) for e in examples}
    plans = [('reference_default', None, None, True)]
    plans += [(f'fixed_{b}', b, None, True) for b in (4, 8, 16, 32)]
    thresholds = (.5, .75, .9, .95, .99, .999)
    plans += [(f'guarded_t{t:g}', None, t, True) for t in thresholds]
    plans += [('unguarded_diagnostic_t0.95', None, .95, False)]
    results, detailed = {}, []
    for name, fixed, threshold, guarded in plans:
        decisions = []
        for e in examples:
            score = scores[e.comparison_id]
            if fixed is not None:
                chosen = {'nfe': fixed, 'selection_mode': 'fixed_baseline'}
            else:
                chosen = choose_nfe(score['pass_probabilities'], model.supported,
                                    experimental=threshold is not None, threshold=threshold or .95,
                                    outside_training_feature_range=score['outside_training_feature_range'] if guarded else False)
            decision = _decision(e, chosen, outcomes, costs, acoustic, fit_ids, families)
            decisions.append(decision)
            detailed.append({'policy': name, **decision})
        results[name] = summarize_decisions(decisions)
    known = [e for e in examples if any(e.mask)]
    output.mkdir(parents=True)
    development = []
    if development_root is not None:
        for directory in sorted((Path(development_root) / 'models').glob('heldout-*/spec-0-seed-*')):
            metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
            preprocessing = json.loads((directory / 'preprocessing.json').read_text(encoding='utf-8'))
            if metadata['feature_spec'] != 'text5':
                raise ValueError('Development evaluator requires canonical text5 models')
            training = [e for e in known if e.comparison_id in preprocessing['fit_comparison_ids']]
            heldout = [e for e in known if e.prompt_family_id in metadata['heldout_families']]
            if not training or not heldout or set(metadata['train_families']) & set(metadata['heldout_families']):
                raise ValueError('Development family/fit partitions are invalid')
            raw = np.asarray([[*[extract_features(e.text)[n] for n in FEATURE_NAMES], e.patch_index] for e in training])
            metadata['training_feature_range'] = {'min': raw.min(axis=0).tolist(), 'max': raw.max(axis=0).tolist()}
            frozen = output / 'development_bundles' / directory.parent.name / directory.name
            frozen.mkdir(parents=True)
            for filename in ('model.npz',):
                shutil.copy2(directory / filename, frozen / filename)
            write(frozen / 'metadata.json', metadata)
            write(frozen / 'preprocessing.json', preprocessing)
            (frozen / 'predict.py').write_bytes((PROJECT / 'training/predictor_bundle.py').read_bytes())
            (frozen / 'features').mkdir()
            for filename in ('__init__.py', 'basic.py', 'extractor.py'):
                shutil.copy2(PROJECT / 'features' / filename, frozen / 'features' / filename)
            write(frozen / 'SHA256.json', {p.relative_to(frozen).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                          for p in frozen.rglob('*') if p.is_file()})
            fold_model = PredictorBundle(frozen)
            decisions = [_decision(e, fold_model.recommend(e.text, e.patch_index, experimental=True),
                                   outcomes, costs, acoustic, set(preprocessing['fit_comparison_ids']),
                                   set(metadata['train_families'])) for e in heldout]
            development.append({'seed': metadata['training_config']['seed'],
                                'training_families': metadata['train_families'],
                                'heldout_families': metadata['heldout_families'],
                                'summary': summarize_decisions(decisions), 'decisions': decisions,
                                'scope': 'Exploratory development fold, already used for model selection; not final test'})
    report = {'source_sha256': hashlib.sha256(observations.read_bytes()).hexdigest(),
              'model_sha256': hashlib.sha256((bundle / 'model.npz').read_bytes()).hexdigest(),
              'cost_sha256': hashlib.sha256(Path(cost_records).read_bytes()).hexdigest(),
              'acoustic_sha256': hashlib.sha256(Path(acoustic_records).read_bytes()).hexdigest(),
              'observations': len(rows), 'comparisons': len(examples), 'known_labels': sum(sum(e.mask) for e in known),
              'reviewed_families': sorted({e.prompt_family_id for e in known}),
              'target_audit': target_audit(known), 'policies': results,
              'thresholds_prespecified_not_fitted': list(thresholds), 'development_folds': development,
              'quality_labels_created': 0, 'deployment_ready': False,
              'limitations': ['Human labels are sparse and correlated; unknowns are not counted as successes.',
                              'Current candidate policy metrics reuse training comparisons.',
                              'Development folds were already used to choose training epochs; they are not untouched final evaluation.',
                              'Acoustic scores are post-generation proxies, not replacements for human labels.',
                              'Emitted NFE counts are isolated interventions, not whole adaptive-trajectory speedups.']}
    write(output / 'offline_evaluation.json', report)
    with (output / 'all_policy_decisions.jsonl').open('w', encoding='utf-8', newline='\n') as fp:
        for record in detailed:
            fp.write(json.dumps(record, allow_nan=False) + '\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--cost-records', type=Path, required=True)
    parser.add_argument('--acoustic-records', type=Path, required=True)
    parser.add_argument('--development-root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.bundle, args.observations, args.cost_records, args.acoustic_records, args.output,
                 development_root=args.development_root)
    print(json.dumps({k: report[k] for k in ('comparisons', 'known_labels', 'target_audit', 'quality_labels_created')}, indent=2))


if __name__ == '__main__':
    main()
