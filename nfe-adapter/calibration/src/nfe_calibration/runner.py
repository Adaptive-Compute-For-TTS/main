"""One calibration experiment: compare calibrators, sweep (schedule, threshold), pick a policy, write it all.

Output folder:

    summary.csv              one row per (method, scope): calibration quality + recommended (k, tau)
    baselines.csv            fixed NFE for every budget, the oracle, and the DP reference at the chosen tau
    <method>__<scope>/       sweep.csv (every k and tau), reliability.csv, metrics.json
    policy.json              for the predictor bundle (nfe-adapter/predictor)
    calibration.json         the record behind policy.json
    data_summary.json        label coverage, pass rates, noise checks
    report.md                the tradeoff, in words and tables
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np

from nfe_calibration import metrics as M
from nfe_calibration.calibrators import NEVER
from nfe_calibration.data import Predictions
from nfe_calibration.export import make_policy, write_json
from nfe_calibration.policy import DEFAULT_SWITCH_FACTOR, make_schedule, oracle_levels, required_levels
from nfe_calibration.report import render_report
from nfe_calibration.stats import clopper_pearson_upper, prompts_needed
from nfe_calibration.sweep import (
    DEFAULT_GRID, DEFAULT_LOOKAHEADS, _boot_counts, crossfit, group_index, pareto, recommend, score_schedule, sweep,
)


@dataclass
class RunConfig:
    methods: tuple = ("identity", "temperature", "platt", "isotonic")
    scopes: tuple = ("shared", "per_budget")
    fallback_nfe: int = 32
    # The fixed NFE that runs today without a predictor. Savings and new failures are measured
    # against it. None = the largest budget.
    baseline_nfe: Optional[int] = None
    max_new_failure: float = 0.02  # target for the 95% upper bound on new failures (share of families)
    folds: int = 6
    seed: int = 0
    n_boot: int = 2000
    grid: tuple = DEFAULT_GRID
    lookaheads: tuple = DEFAULT_LOOKAHEADS
    switch_factor: float = DEFAULT_SWITCH_FACTOR  # switch cost, as a multiple of one patch at the new NFE
    objective: str = "saved_optimized"  # or "saved_eager"
    bound: str = "auto"  # "family", "patch", or "auto" (patch for patch-level data, else family)
    policy_version: str = "calib-v0"
    max_text_chars: int = 1000
    provenance: dict = field(default_factory=dict)  # free-form: data, labels, model, git sha
    budgets: tuple = ()  # filled in by run()

    @property
    def baseline(self) -> int:
        return max(self.budgets) if self.baseline_nfe is None else self.baseline_nfe


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()})


def data_summary(preds: Predictions, cfg: RunConfig) -> dict:
    y, m = preds.y, preds.mask
    full = preds.fully_labeled
    lens = [len(u) for u in preds.utterances()]
    known = m.sum(axis=0)
    return {
        "unit": "audio_patch" if preds.is_patch_level else "request",
        "n_patches": len(preds.keys),
        "n_utterances": len(lens),
        "patches_per_utterance": {"mean": float(np.mean(lens)), "max": int(np.max(lens))},
        "n_groups": preds.n_groups,
        "n_prompts": preds.n_prompts,
        "seeds": sorted({k[3] for k in preds.keys}),
        "speakers": sorted({k[2] for k in preds.keys}),
        "budgets": list(preds.budgets),
        "label_coverage_by_nfe": {int(b): float(m[:, j].mean()) for j, b in enumerate(preds.budgets)},
        "pass_rate_by_nfe": {int(b): (float(y[m[:, j], j].mean()) if known[j] else None)
                             for j, b in enumerate(preds.budgets)},
        "failures_by_nfe": {int(b): int(((1 - y[:, j]) * m[:, j]).sum()) for j, b in enumerate(preds.budgets)},
        "fully_labeled_patches": int(full.sum()),
        # Among fully labeled patches only:
        "no_acceptable_budget": int((y[full].sum(axis=1) == 0).sum()),
        "non_monotone_patches": int(np.sum(np.any(np.diff(y[full], axis=1) < 0, axis=1))),
        "raw": M.summary(preds.p, preds.y, mask=preds.mask),
        "best_possible_new_failure_ub": clopper_pearson_upper(0, preds.n_groups),
        "groups_needed_for_target": prompts_needed(cfg.max_new_failure) if 0 < cfg.max_new_failure < 1 else None,
    }


def run(preds: Predictions, cfg: RunConfig, out_dir: Union[str, Path]) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.budgets = tuple(preds.budgets)
    for name, nfe in (("fallback", cfg.fallback_nfe), ("baseline", cfg.baseline)):
        if nfe not in preds.budgets:
            raise ValueError(f"{name} NFE {nfe} is not one of the budgets {list(preds.budgets)}")
    patch_level = preds.is_patch_level
    bound = cfg.bound if cfg.bound != "auto" else ("patch" if patch_level else "family")
    cfg.bound = bound

    summary_rows, candidates = [], []
    for method in cfg.methods:
        for scope in cfg.scopes:
            if method == "identity" and scope == "per_budget":
                continue  # same as shared
            name = f"{method}__{scope}"
            q, cal = crossfit(preds, method, scope, cfg.folds, cfg.seed)
            res = sweep(q, preds, cfg.fallback_nfe, cfg.baseline, cfg.grid, cfg.lookaheads, cfg.switch_factor,
                        cfg.n_boot, cfg.seed)
            rec = recommend(res, cfg.max_new_failure, cfg.objective, bound)
            cv = M.summary(q, preds.y, mask=preds.mask)
            per_budget = {int(b): (M.summary(q[:, j], preds.y[:, j], mask=preds.mask[:, j])
                                   if preds.mask[:, j].any() else None) for j, b in enumerate(preds.budgets)}
            _write_csv(out / name / "sweep.csv", res.rows)
            _write_csv(out / name / "reliability.csv", M.reliability_table(q[preds.mask], preds.y[preds.mask]))
            write_json(out / name / "metrics.json", {"crossfit": cv, "crossfit_by_nfe": per_budget,
                                                    "calibration_params_full_fit": cal.params()})
            g = (lambda k: rec[k] if rec else None)
            summary_rows.append({
                "method": method, "scope": scope,
                "cv_brier": cv["brier"], "cv_log_loss": cv["log_loss"], "cv_ece": cv["ece"],
                "rec_rule": g("rule"), "rec_lookahead": g("lookahead"), "rec_tau": g("tau"),
                "rec_failure_rate": g("failure_rate"), "rec_new_failures": g("new_failures"),
                "rec_new_failure_ub": g("new_failure_ub"), "rec_new_patch_ub": g("new_patch_ub"), "rec_saved_optimized": g("saved_optimized"),
                "rec_saved_eager": g("saved_eager"), "rec_switches_per_utterance": g("switches_per_utterance"),
                "rec_fallback_rate": g("fallback_rate"), "rec_mean_nfe": g("mean_nfe"), "rec_coverage": g("coverage"),
            })
            candidates.append((name, cal, res, rec, cv, q))

    _write_csv(out / "summary.csv", summary_rows)

    # Pick: most saved under the objective among recommended configs; ties to the better cross-fitted Brier.
    viable = [c for c in candidates if c[3] is not None]
    if viable:
        name, cal, res, rec, cv, q = max(viable, key=lambda c: (round(c[3][cfg.objective], 12), -c[4]["brier"]))
        raw_thresholds, lookahead = cal.raw_thresholds(rec["tau"]), rec["lookahead"]
        decision, fallback = "adaptive", cfg.fallback_nfe
    else:
        # Nothing meets the target: always fall back, to the baseline NFE (a weaker fallback was part of
        # what failed). No raw output below 1.0 reaches a threshold of 1.0.
        name, cal, res, rec, cv, q = min(candidates, key=lambda c: c[4]["brier"])
        raw_thresholds, lookahead = [NEVER] * len(preds.budgets), 1
        decision, fallback = "always_fallback", cfg.baseline

    base = _baselines(preds, cfg, q, rec)
    _write_csv(out / "baselines.csv", base)

    policy = make_policy(cfg.policy_version, preds.budgets, raw_thresholds, fallback, cfg.max_text_chars,
                         lookahead=lookahead if patch_level else None)
    write_json(out / "policy.json", policy)
    record = {
        "policy_version": cfg.policy_version,
        "created": _dt.date.today().isoformat(),
        "unit": "audio_patch" if patch_level else "request",
        "decision": decision,
        "selected": name if viable else None,
        "method": cal.method, "scope": cal.scope,
        "rule": rec["rule"] if rec else "independent",
        "lookahead_patches": lookahead,
        "tau_calibrated": rec["tau"] if rec else None,
        "raw_thresholds": raw_thresholds,
        "fallback_nfe": fallback,
        "fallback_nfe_requested": cfg.fallback_nfe,
        "baseline_nfe": cfg.baseline,
        "switch_factor": cfg.switch_factor,
        "objective": cfg.objective,
        "target_max_new_failure": cfg.max_new_failure,
        "bound": bound,
        "selection_rule": ("max saving (objective, > 0) s.t. " + (
            "exact one-sided 95% bound on the share of prompt families with any new failure" if bound == "family" else
            "95% family-bootstrap bound (floored at the exact zero-failure bound for the family count) on the share "
            "of patches with a new failure") + " <= target; a new failure fails at the chosen NFE and passes at the baseline"),
        "expected": rec,
        "calibration_params": cal.params(),
        "crossfit_metrics": cv,
        "folds": cfg.folds, "seed": cfg.seed, "n_boot": cfg.n_boot,
        "provenance": cfg.provenance,
    }
    write_json(out / "calibration.json", record)
    data = data_summary(preds, cfg)
    write_json(out / "data_summary.json", data)
    (out / "report.md").write_text(
        render_report(cfg, data, summary_rows, base, record, res.rows, pareto(res.rows, cfg.objective), res.reference),
        encoding="utf-8")
    return record


def _baselines(preds: Predictions, cfg: RunConfig, q: np.ndarray, rec: Optional[dict]) -> list[dict]:
    """Fixed NFE per budget, the oracle, and (patch level) the DP reference at the chosen tau."""
    g_idx = group_index(preds)
    counts = _boot_counts(int(g_idx.max()) + 1, cfg.n_boot, cfg.seed)
    n = len(preds.keys)
    none = np.zeros(n, dtype=bool)

    def score(label, chosen, fell=none):
        return {"policy": label, **score_schedule(preds, chosen, fell, cfg.baseline, cfg.switch_factor, g_idx, counts)}

    rows = [score(f"fixed_nfe_{b}", np.full(n, j)) for j, b in enumerate(preds.budgets)]
    rows.append(score("oracle", oracle_levels(preds, cfg.baseline)))
    if rec is not None and preds.is_patch_level:
        req, fell = required_levels(q, [rec["tau"]] * len(preds.budgets), preds.budgets, cfg.fallback_nfe)
        rows.append(score(f"dp_reference_tau_{rec['tau']}",
                          make_schedule(preds, req, "dp_reference", switch_factor=cfg.switch_factor), fell))
    return rows
