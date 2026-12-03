"""Nine-budget diagnostics on known isolated counterfactual validation labels.

No threshold is selected or certified here. Unknown outcomes remain explicit,
and fixed-budget comparisons use the same fully reviewed contexts.
"""
import numpy as np
from training.contracts import CANDIDATE_NFES


def evaluate(probabilities,targets,mask,*,families,comparison_ids,thresholds=(.5,.7,.8,.9,.95,.99)):
    p,y,m=map(np.asarray,(probabilities,targets,mask))
    if not np.isin(m,[0,1]).all():raise ValueError('Evaluation mask must be binary')
    m=m.astype(bool)
    shape=(len(families),len(CANDIDATE_NFES))
    if (p.shape!=shape or y.shape!=shape or m.shape!=shape or len(comparison_ids)!=shape[0]
            or not np.isfinite(p).all() or np.any((p<0)|(p>1))
            or not np.isin(y[m],[0,1]).all()):raise ValueError('Invalid nine-budget evaluation arrays')
    if len(set(comparison_ids))!=len(comparison_ids):raise ValueError('Duplicate validation context')
    budgets=np.asarray(CANDIDATE_NFES);complete=m.all(axis=1);n=len(families)
    def stats(indices):
        observed=m[np.arange(n),indices];passed=y[np.arange(n),indices].astype(bool)
        choices=budgets[indices];known_fail=observed&~passed
        paired=complete
        return {'contexts':n,'known_selected_outcomes':int(observed.sum()),'unknown_selected_outcomes':int((~observed).sum()),
            'known_selected_failures':int(known_fail.sum()),'mean_selected_nfe':float(choices.mean()) if n else None,
            'nominal_nfe_saving_vs32':float(1-choices.mean()/32) if n else None,
            'selection_counts':{str(b):int((choices==b).sum()) for b in CANDIDATE_NFES},
            'fully_reviewed_paired_contexts':int(paired.sum()),
            'paired_failures':int((known_fail&paired).sum()),
            'paired_failure_rate':float(known_fail[paired].mean()) if paired.any() else None,
            'paired_mean_nfe':float(choices[paired].mean()) if paired.any() else None,
            'paired_nominal_saving_vs32':float(1-choices[paired].mean()/32) if paired.any() else None}
    by_budget={}
    for i,b in enumerate(CANDIDATE_NFES):
        observed=m[:,i];truth=y[:,i];predicted_fail=p[:,i]<.95;failures=observed&(truth==0)
        by_budget[str(b)]={'known':int(observed.sum()),'pass':int((observed&(truth==1)).sum()),'fail':int(failures.sum()),
            'unknown':int((~observed).sum()),'brier':float(((p[:,i]-truth)**2)[observed].mean()) if observed.any() else None,
            'diagnostic_pass_threshold':.95,'failures_below_threshold':int((failures&predicted_fail).sum()),
            'missed_failures_at_threshold':int((failures&~predicted_fail).sum()),
            'failure_recall_at_threshold':float(predicted_fail[failures].mean()) if failures.any() else None}
    policies={}
    for threshold in thresholds:
        if not 0<threshold<=1:raise ValueError('Threshold outside (0,1]')
        qualifies=p>=threshold;indices=np.where(qualifies.any(axis=1),qualifies.argmax(axis=1),len(budgets)-1)
        policies[str(threshold)]={**stats(indices),'fallback_to32_count':int((~qualifies.any(axis=1)).sum()),
            'selected_nfe_by_context':{cid:int(budgets[i]) for cid,i in zip(comparison_ids,indices)}}
    return {'schema':'nine-nfe-isolated-validation-v2','contexts':n,'prompt_families':len(set(families)),
        'known_outcomes':int(m.sum()),'unknown_outcomes':int((~m).sum()),'by_budget':by_budget,
        'fixed_budget_baselines':{str(b):stats(np.full(n,i,dtype=int)) for i,b in enumerate(CANDIDATE_NFES)},
        'threshold_sweep':policies,'threshold_selected':False,'threshold_calibrated':False,
        'quality_certified':False,'scope':'Isolated patch interventions under fixed32 context. Nominal patch NFE cost excludes feature overhead and is not measured end-to-end latency. Unknown selected outcomes are not successes. Comparisons use a common all-nine-reviewed context subset. This does not certify a mixed adaptive rollout.'}
