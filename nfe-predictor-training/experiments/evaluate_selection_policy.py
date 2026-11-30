"""Report budget decisions, label coverage and actual isolated-intervention cost.

This evaluates the existing pilot, including training comparisons. It must not
be presented as independent validation or full adaptive speech generation.
"""
import argparse
import hashlib
import json
from pathlib import Path

from training.predictor_bundle import PredictorBundle
from training.targets import read_observations, build_targets


def evaluate(bundle, observations, cost_records):
    model = PredictorBundle(bundle)
    rows = read_observations(observations)
    examples = build_targets(rows)
    outcomes = {(r['comparison_id'], r['nfe']): r['quality_pass'] for r in rows}
    raw_costs = [json.loads(line) for line in Path(cost_records).read_text(encoding='utf-8').splitlines()]
    costs = {(r['comparison_id'], r['nfe']): r for r in raw_costs}
    if len(costs) != len(raw_costs) or set(costs) != set(outcomes):
        raise ValueError('Cost records must match the observation contexts and budgets exactly once')
    fit_ids = set(json.loads((Path(bundle) / 'preprocessing.json').read_text(encoding='utf-8'))['fit_comparison_ids'])
    policies = {}
    for name in ('reference_default', 'experimental_0_95', 'fixed_4_baseline', 'fixed_32_baseline'):
        decisions = []
        for e in examples:
            if name.startswith('fixed_'):
                budget = 4 if name == 'fixed_4_baseline' else 32
                decision = {'nfe': budget, 'selection_mode': 'fixed_baseline'}
            else:
                result = model.recommend(e.text, e.patch_index, experimental=name == 'experimental_0_95')
                budget = result['nfe']
                decision = {k: result[k] for k in ('nfe', 'reason', 'selection_mode', 'outside_training_feature_range')}
            cost = costs[(e.comparison_id, budget)]
            decisions.append({**decision, 'comparison_id': e.comparison_id,
                              'seen_in_training': e.comparison_id in fit_ids,
                              'seen_family_in_training': e.prompt_family_id in model.metadata['train_families'],
                              'selected_quality_pass': outcomes[(e.comparison_id, budget)],
                              'fixed_32_quality_pass': outcomes[(e.comparison_id, 32)],
                              'reference_emitted_nfe': cost['reference_emitted_nfe'],
                              'candidate_emitted_nfe': cost['candidate_emitted_nfe']})
        known = [d for d in decisions if d['selected_quality_pass'] is not None]
        paired = [d for d in known if d['fixed_32_quality_pass'] is not None]
        total_reference = sum(d['reference_emitted_nfe'] for d in decisions)
        policies[name] = {'comparisons': len(decisions),
                          'selected_nfe_counts': {str(b): sum(d['nfe'] == b for d in decisions) for b in (4, 8, 16, 32)},
                          'known_selected_outcomes': len(known), 'known_pass': sum(d['selected_quality_pass'] is True for d in known),
                          'known_fail': sum(d['selected_quality_pass'] is False for d in known),
                          'unknown_selected_outcomes': len(decisions) - len(known),
                          'paired_with_reviewed_fixed_32': len(paired),
                          'known_outcomes_outside_training_comparisons': sum(not d['seen_in_training'] for d in known),
                          'known_outcomes_outside_training_families': sum(not d['seen_family_in_training'] for d in known),
                          'isolated_intervention_emitted_nfe_saved_fraction': 1 - sum(d['candidate_emitted_nfe'] for d in decisions) / total_reference,
                          'decisions': decisions}
    return {'source_sha256': hashlib.sha256(Path(observations).read_bytes()).hexdigest(),
            'cost_records_sha256': hashlib.sha256(Path(cost_records).read_bytes()).hexdigest(),
            'policy': model.selection_policy, 'threshold_calibrated': False,
            'evaluation_scope': 'Training/resubstitution plus unreviewed pilot contexts; not held-out quality validation',
            'policies': policies,
            'limitations': ['Training overlap is reported explicitly; source-file differences alone do not establish independent validation.',
                            'Unknown selected outcomes are not treated as successes.',
                            'Preset 0.95 is not a calibrated 95% quality guarantee.',
                            'Costs are sums from isolated target-patch interventions, not end-to-end adaptive speedup.']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--cost-records', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Use a new report path')
    report = evaluate(args.bundle, args.observations, args.cost_records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({name: {k: v for k, v in value.items() if k != 'decisions'}
                      for name, value in report['policies'].items()}, indent=2))


if __name__ == '__main__':
    main()
