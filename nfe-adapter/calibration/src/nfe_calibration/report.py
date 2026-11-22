"""report.md: the quality-compute tradeoff of one calibration run, as tables."""

from __future__ import annotations


def _f(x, digits: int = 3) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def _table(header: list, rows: list) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _tau_ranges(rows: list) -> list[dict]:
    """Merge consecutive thresholds that give the same decisions into one tau range."""
    merged = []
    for r in sorted(rows, key=lambda r: r["tau"]):
        sig = (r["failure_rate"], r["saved_nfe"], r["fallback_rate"])
        if merged and merged[-1]["sig"] == sig:
            merged[-1]["tau_hi"] = r["tau"]
        else:
            merged.append({"sig": sig, "tau_lo": r["tau"], "tau_hi": r["tau"], "row": r})
    return merged


def render_report(cfg, data: dict, summary_rows: list, base: list, record: dict, sweep_rows: list,
                  pareto_rows: list, reference_failure_rate: float) -> str:
    prov = cfg.provenance or {}
    L = []
    L.append(f"# NFE predictor calibration: {cfg.policy_version}\n")
    if prov.get("status"):
        L.append(f"> **{prov['status']}**\n")
    L.append(_table(["", ""], [
        ["Created", record["created"]],
        ["Predictions", prov.get("predictions", "–")],
        ["Model", prov.get("model", "–")],
        ["Labels", prov.get("labels", "–")],
        ["Code", prov.get("git", "–")],
    ]))

    L.append("\n## Data\n")
    pr, fl = data["pass_rate_by_nfe"], data["failures_by_nfe"]
    L.append(f"{data['n_utterances']} utterances from {data['n_prompts']} prompts, seeds {data['seeds']}. "
             f"Budgets: {data['budgets']}. Fallback NFE {cfg.fallback_nfe}; savings are against running "
             f"every utterance at NFE {cfg.baseline}, which is also the quality reference for excess failure.\n")
    L.append(_table(["NFE"] + [str(b) for b in data["budgets"]],
                    [["pass rate"] + [_pct(pr[b]) for b in data["budgets"]],
                     ["failures"] + [str(fl[b]) for b in data["budgets"]]]))
    L.append("")
    L.append(f"- Utterances with no passing budget: {data['no_acceptable_budget']}.")
    L.append(f"- Utterances that pass at some NFE and then fail at a larger one: "
             f"{data['non_monotone_utterances']} of {data['n_utterances']}. Many of these mean the labels "
             f"are noisy (one generation per cell), and a text-only model cannot predict noise.")
    L.append(f"- With {data['n_prompts']} prompts, the best possible 95% upper bound on new failures (zero seen) is "
             f"{_pct(data['best_possible_new_failure_ub'])}. To show <= {_pct(cfg.max_new_failure)} needs at least "
             f"{data['prompts_needed_for_target']} prompts with zero new failures.")

    L.append("\n## Fixed budgets and the oracle\n")
    L.append("The oracle picks the smallest passing budget for each utterance. No predictor can beat it.\n")
    L.append(_table(["policy", "failure rate", "mean NFE", "NFE saved", "eager RTF saved"],
                    [[r["policy"], _pct(r["failure_rate"]), _f(r["mean_nfe"], 1), _pct(r["saved_nfe"]),
                      _pct(r["saved_rtf_eager"])] for r in base]))

    L.append("\n## Calibrators (cross-fitted by prompt)\n")
    raw = data["raw"]
    L.append(f"Raw model output: Brier {_f(raw['brier'])}, ECE {_f(raw['ece'])} (in-sample, all budgets pooled). "
             f"Lower is better for both. The table scores each calibrator on prompts it did not see.\n")
    L.append(_table(
        ["method", "scope", "Brier", "log loss", "ECE", "rec. tau", "failure", "new failures", "new (95% UB)",
         "NFE saved", "fallback"],
        [[r["method"], r["scope"], _f(r["cv_brier"]), _f(r["cv_log_loss"]), _f(r["cv_ece"]), _f(r["rec_tau"], 3),
          _pct(r["rec_failure_rate"]), _f(r["rec_new_failures"]), _pct(r["rec_new_failure_ub"]), _pct(r["rec_saved_nfe"]),
          _pct(r["rec_fallback_rate"])] for r in summary_rows]))

    L.append("\n## Selected policy\n")
    rec = record["expected"]
    if record["decision"] == "always_fallback":
        L.append(f"No threshold keeps the exact 95% upper bound on new failures at or below "
                 f"{_pct(cfg.max_new_failure)}. `policy.json` therefore sends every request to the fallback, "
                 f"set to the baseline NFE {record['fallback_nfe']} (requested: {record['fallback_nfe_requested']}). "
                 f"Every raw threshold is 1.0. The tradeoff below shows what a looser target would buy.\n")
    else:
        L.append(f"`{record['selected']}` at calibrated tau = {_f(record['tau_calibrated'], 3)}. Target: new "
                 f"failures (fail at the chosen NFE, pass at fixed NFE {cfg.baseline}) in at most "
                 f"{_pct(cfg.max_new_failure)} of prompts, exact one-sided 95% upper bound.\n")
        L.append(_table(["", ""], [
            ["failure rate", f"{_pct(rec['failure_rate'])} (95% CI {_pct(rec['failure_lo'])}–{_pct(rec['failure_hi'])})"],
            [f"fixed NFE {cfg.baseline} failure rate", _pct(reference_failure_rate)],
            ["excess failure", f"{_pct(rec['excess_failure'])} (bootstrap 95% UB {_pct(rec['excess_failure_hi'])})"],
            ["new failures", f"{rec['new_failures']} clips in {rec['harmed_prompts']} prompts (exact 95% UB {_pct(rec['new_failure_ub'])} of prompts)"],
            ["NFE saved", f"{_pct(rec['saved_nfe'])} (95% CI {_pct(rec['saved_nfe_lo'])}–{_pct(rec['saved_nfe_hi'])})"],
            ["eager RTF saved", _pct(rec["saved_rtf_eager"])],
            ["fallback rate", _pct(rec["fallback_rate"])],
            ["mean NFE", _f(rec["mean_nfe"], 1)],
            ["chosen NFE counts", ", ".join(f"{b}: {n}" for b, n in rec["nfe_counts"].items())],
        ]))
    L.append("\n`policy.json` thresholds are in the model's raw output space. They are the calibrated tau mapped "
             "back through the calibrator, so the predictor applies them to its raw sigmoid outputs:\n")
    L.append(_table(["NFE"] + [str(b) for b in data["budgets"]],
                    [["raw threshold"] + [_f(t, 4) for t in record["raw_thresholds"]]]))
    L.append("\nA raw threshold of 1.0 turns that budget off in practice.")

    L.append(f"\n## Tradeoff for `{record['selected'] or record['method'] + '__' + record['scope']}`\n")
    L.append("Pareto front over the threshold sweep (lower failure, more NFE saved). Thresholds that give the "
             "same decisions are merged. Full sweep: `<method>__<scope>/sweep.csv`.\n")
    front = {id(r) for r in pareto_rows}
    rows = []
    for g in _tau_ranges(sweep_rows):
        r = g["row"]
        if not any(id(x) in front for x in sweep_rows if g["tau_lo"] <= x["tau"] <= g["tau_hi"]):
            continue
        tau = _f(g["tau_lo"], 3) if g["tau_lo"] == g["tau_hi"] else f"{_f(g['tau_lo'], 3)}–{_f(g['tau_hi'], 3)}"
        rows.append([tau, _pct(r["failure_rate"]), str(r["new_failures"]), _pct(r["new_failure_ub"]), _pct(r["saved_nfe"]),
                     _pct(r["fallback_rate"]), _f(r["mean_nfe"], 1)])
    L.append(_table(["tau", "failure", "new failures", "new (95% UB)", "NFE saved", "fallback", "mean NFE"], rows))

    L.append("\n## How to read this\n")
    L.append("- Every number comes from cross-fitted (out-of-fold) probabilities, split by prompt. The threshold "
             "is still tuned on the same prompts, so expect the held-out result to be a little worse. "
             "Nishant's held-out comparison is the final check.")
    L.append("- Bootstrap intervals resample prompts, not clips, because clips of one prompt are not independent. "
             "The selection uses the exact bound on new failures instead, because a bootstrap bound is 0 whenever "
             "no failure is seen.")
    L.append("- RTF savings use the eager-path fit RTF = 0.35 + 0.117 x NFE (quality-evals PHASE2_RESULTS.md). "
             "The optimized path has a different fit.")
    if prov.get("caveats"):
        for c in prov["caveats"]:
            L.append(f"- {c}")
    return "\n".join(L) + "\n"
