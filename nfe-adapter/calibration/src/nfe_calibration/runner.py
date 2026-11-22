"""One calibration experiment: compare calibrators, sweep thresholds, pick a policy, write everything.

Output folder:

    summary.csv              one row per (method, scope): calibration quality + recommended tau
    baselines.csv            fixed NFE for every budget, and the oracle
    <method>__<scope>/       sweep.csv (every tau), reliability.csv, metrics.json
    policy.json              for the predictor bundle (nfe-adapter/predictor)
    calibration.json         the record behind policy.json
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
from nfe_calibration.policy import evaluate, fixed_choice, oracle_choice
from nfe_calibration.report import render_report
from nfe_calibration.stats import clopper_pearson_upper, prompts_needed
from nfe_calibration.sweep import DEFAULT_GRID, crossfit, pareto, recommend, sweep


@dataclass
class RunConfig:
    methods: tuple = ("identity", "temperature", "platt", "isotonic")
    scopes: tuple = ("shared", "per_budget")
    fallback_nfe: int = 32
    # The fixed budget that runs today without a predictor. Savings and excess failure are measured
    # against it. None = the largest budget.
    baseline_nfe: Optional[int] = None
    max_new_failure: float = 0.02  # target for the 95% upper bound on new failures (share of prompts)
    folds: int = 6
    seed: int = 0
    n_boot: int = 2000
    grid: tuple = DEFAULT_GRID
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


def baselines(preds: Predictions, cfg: RunConfig) -> list[dict]:
    n = len(preds.keys)
    rows = []
    for b in preds.budgets:
        rows.append({"policy": f"fixed_nfe_{b}", **evaluate(*fixed_choice(n, b), preds.y, preds.budgets, cfg.baseline)})
    rows.append({"policy": "oracle", **evaluate(*oracle_choice(preds.y, preds.budgets, cfg.fallback_nfe),
                                                preds.y, preds.budgets, cfg.baseline)})
    return rows


def data_summary(preds: Predictions, cfg: RunConfig) -> dict:
    y = preds.y
    return {
        "n_utterances": len(preds.keys),
        "n_prompts": preds.n_prompts,
        "seeds": sorted({k[1] for k in preds.keys}),
        "budgets": list(preds.budgets),
        "pass_rate_by_nfe": {int(b): float(y[:, j].mean()) for j, b in enumerate(preds.budgets)},
        "failures_by_nfe": {int(b): int((1 - y[:, j]).sum()) for j, b in enumerate(preds.budgets)},
        "no_acceptable_budget": int((y.sum(axis=1) == 0).sum()),
        # Failures that a larger budget does not fix in a row: a sign of label noise, not of difficulty.
        "non_monotone_utterances": int(np.sum(np.any(np.diff(y, axis=1) < 0, axis=1))),
        "raw": M.summary(preds.p, preds.y),
        "best_possible_new_failure_ub": clopper_pearson_upper(0, preds.n_prompts),
        "prompts_needed_for_target": prompts_needed(cfg.max_new_failure) if 0 < cfg.max_new_failure < 1 else None,
    }


def run(preds: Predictions, cfg: RunConfig, out_dir: Union[str, Path]) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if cfg.fallback_nfe not in preds.budgets:
        raise ValueError(f"fallback NFE {cfg.fallback_nfe} is not one of the budgets {list(preds.budgets)}")
    cfg.budgets = tuple(preds.budgets)
    if cfg.baseline not in preds.budgets:
        raise ValueError(f"baseline NFE {cfg.baseline} is not one of the budgets {list(preds.budgets)}")

    summary_rows, candidates = [], []
    for method in cfg.methods:
        for scope in cfg.scopes:
            if method == "identity" and scope == "per_budget":
                continue  # same as shared
            name = f"{method}__{scope}"
            q, cal = crossfit(preds, method, scope, cfg.folds, cfg.seed)
            res = sweep(q, preds, cfg.fallback_nfe, cfg.baseline, cfg.grid, cfg.n_boot, cfg.seed)
            rec = recommend(res, cfg.max_new_failure)
            cv = M.summary(q, preds.y)
            per_budget = {int(b): M.summary(q[:, j], preds.y[:, j]) for j, b in enumerate(preds.budgets)}
            _write_csv(out / name / "sweep.csv", res.rows)
            _write_csv(out / name / "reliability.csv", M.reliability_table(q, preds.y))
            write_json(out / name / "metrics.json", {"crossfit": cv, "crossfit_by_nfe": per_budget,
                                                    "calibration_params_full_fit": cal.params()})
            row = {
                "method": method, "scope": scope,
                "cv_brier": cv["brier"], "cv_log_loss": cv["log_loss"], "cv_ece": cv["ece"],
                "rec_tau": rec["tau"] if rec else None,
                "rec_failure_rate": rec["failure_rate"] if rec else None,
                "rec_new_failures": rec["new_failures"] if rec else None,
                "rec_new_failure_ub": rec["new_failure_ub"] if rec else None,
                "rec_saved_nfe": rec["saved_nfe"] if rec else None,
                "rec_saved_rtf_eager": rec["saved_rtf_eager"] if rec else None,
                "rec_fallback_rate": rec["fallback_rate"] if rec else None,
                "rec_mean_nfe": rec["mean_nfe"] if rec else None,
            }
            summary_rows.append(row)
            candidates.append((name, cal, res, rec, cv))

    _write_csv(out / "summary.csv", summary_rows)
    base = baselines(preds, cfg)
    _write_csv(out / "baselines.csv", base)

    # Pick: most compute saved among recommended configs; ties to the better cross-fitted Brier.
    viable = [c for c in candidates if c[3] is not None]
    if viable:
        name, cal, res, rec, cv = max(viable, key=lambda c: (round(c[3]["saved_nfe"], 12), -c[4]["brier"]))
        raw_thresholds = cal.raw_thresholds(rec["tau"])
        decision, fallback = "adaptive", cfg.fallback_nfe
    else:
        # Nothing meets the target: ship a policy that always falls back (no threshold below 1.0 is met),
        # and fall back to the baseline NFE. A weaker fallback was part of what failed the target.
        name, cal, res, rec, cv = min(candidates, key=lambda c: c[4]["brier"])  # best calibrator, for the report
        raw_thresholds = [NEVER] * len(preds.budgets)
        decision, fallback = "always_fallback", cfg.baseline

    policy = make_policy(cfg.policy_version, preds.budgets, raw_thresholds, fallback, cfg.max_text_chars)
    write_json(out / "policy.json", policy)
    record = {
        "policy_version": cfg.policy_version,
        "created": _dt.date.today().isoformat(),
        "decision": decision,
        "selected": name if viable else None,
        "method": cal.method, "scope": cal.scope,
        "tau_calibrated": rec["tau"] if rec else None,
        "raw_thresholds": raw_thresholds,
        "fallback_nfe": fallback,
        "fallback_nfe_requested": cfg.fallback_nfe,
        "baseline_nfe": cfg.baseline,
        "target_max_new_failure": cfg.max_new_failure,
        "selection_rule": "max saved NFE s.t. exact one-sided 95% upper bound on the share of prompts "
                          "with a new failure (fails at the chosen NFE, passes at the baseline NFE) <= target",
        "expected": rec,
        "calibration_params": cal.params(),
        "crossfit_metrics": cv,
        "folds": cfg.folds, "seed": cfg.seed, "n_boot": cfg.n_boot,
        "provenance": cfg.provenance,
    }
    write_json(out / "calibration.json", record)

    data = data_summary(preds, cfg)
    write_json(out / "data_summary.json", data)
    sel_res = res
    report = render_report(cfg, data, summary_rows, base, record, sel_res.rows, pareto(sel_res.rows),
                           sel_res.reference_failure_rate)
    (out / "report.md").write_text(report, encoding="utf-8")
    return record
