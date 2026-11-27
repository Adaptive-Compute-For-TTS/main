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


def _sched(r) -> str:
    return "independent" if r["lookahead"] == 1 else f"lookahead {r['lookahead']}"


def render_report(cfg, data: dict, summary_rows: list, base: list, record: dict, sweep_rows: list,
                  pareto_rows: list, reference: dict) -> str:
    prov = cfg.provenance or {}
    patch = data["unit"] == "audio_patch"
    obj = cfg.objective
    ub = "new_patch_ub" if cfg.bound == "patch" else "new_failure_ub"
    unit = "patches" if cfg.bound == "patch" else "families"
    L = [f"# NFE predictor calibration: {cfg.policy_version}\n"]
    if prov.get("status"):
        L.append(f"> **{prov['status']}**\n")
    L.append(_table(["", ""], [
        ["Created", record["created"]], ["Unit", data["unit"]],
        ["Predictions", prov.get("predictions", "–")], ["Model", prov.get("model", "–")],
        ["Labels", prov.get("labels", "–")], ["Code", prov.get("git", "–")],
    ]))

    L.append("\n## Data\n")
    b = data["budgets"]
    L.append(f"{data['n_patches']} patches in {data['n_utterances']} utterances "
             f"({_f(data['patches_per_utterance']['mean'], 1)} patches each on average), {data['n_prompts']} prompts "
             f"in {data['n_groups']} families, seeds {data['seeds']}. Fallback NFE {cfg.fallback_nfe}. Savings and "
             f"new failures are measured against fixed NFE {cfg.baseline}.\n")
    L.append(_table(["NFE"] + [str(x) for x in b], [
        ["labeled"] + [_pct(data["label_coverage_by_nfe"][x]) for x in b],
        ["pass rate"] + [_pct(data["pass_rate_by_nfe"][x]) for x in b],
        ["failures"] + [str(data["failures_by_nfe"][x]) for x in b],
    ]))
    L.append("")
    L.append(f"- Fully labeled patches: {data['fully_labeled_patches']} of {data['n_patches']}. Among them, "
             f"{data['no_acceptable_budget']} pass at no budget, and {data['non_monotone_patches']} pass at some "
             f"NFE and fail at a larger one (a sign of label noise).")
    L.append(f"- Quality bar: new failures as a share of **{unit}**. With {data['n_groups']} families, the best "
             f"possible 95% bound is "
             f"{_pct(data['best_possible_new_failure_ub'])}; a target of {_pct(cfg.max_new_failure)} needs at least "
             f"{data['groups_needed_for_target']} families with zero new failures.")

    L.append("\n## Fixed budgets, oracle and reference\n")
    L.append("The oracle picks the smallest budget with a known pass for each patch. No predictor beats it. "
             + ("`dp_reference` is the cheapest schedule for the chosen tau if the patch count were known in "
                "advance; the online rule cannot beat it.\n" if patch else "\n"))
    hdr = ["policy", "failure", "coverage", "mean NFE", "saved (eager)"]
    if patch:
        hdr += [f"saved (switch x{_f(cfg.switch_factor, 0)})", "switches/utt"]
    rows = []
    for r in base:
        row = [r["policy"], _pct(r["failure_rate"]), _pct(r["coverage"]), _f(r["mean_nfe"], 1), _pct(r["saved_eager"])]
        if patch:
            row += [_pct(r["saved_optimized"]), _f(r["switches_per_utterance"], 1)]
        rows.append(row)
    L.append(_table(hdr, rows))

    L.append("\n## Calibrators (cross-fitted by family)\n")
    raw = data["raw"]
    L.append(f"Raw model output on known labels: Brier {_f(raw['brier'])}, ECE {_f(raw['ece'])}. Lower is better. "
             f"The table scores each calibrator on families it did not see, with its recommended schedule.\n")
    L.append(_table(
        ["method", "scope", "Brier", "ECE", "schedule", "tau", "failure", "new (95% UB)", "saved", "switches/utt",
         "fallback"],
        [[r["method"], r["scope"], _f(r["cv_brier"]), _f(r["cv_ece"]),
          ("–" if r["rec_lookahead"] is None else _sched({"lookahead": r["rec_lookahead"]})), _f(r["rec_tau"]),
          _pct(r["rec_failure_rate"]), _pct(r[f"rec_{ub}"]),
          _pct(r[f"rec_{obj}"]), _f(r["rec_switches_per_utterance"], 1), _pct(r["rec_fallback_rate"])]
         for r in summary_rows]))

    L.append("\n## Selected policy\n")
    rec = record["expected"]
    if record["decision"] == "always_fallback":
        L.append(f"Nothing saves compute while keeping the 95% bound on new failures ({unit}) at or below "
                 f"{_pct(cfg.max_new_failure)}. "
                 f"`policy.json` sends every request to the baseline NFE {record['fallback_nfe']} "
                 f"(requested fallback: {record['fallback_nfe_requested']}); every raw threshold is 1.0.\n")
    else:
        L.append(f"`{record['selected']}`, {_sched(rec)}, calibrated tau = {_f(rec['tau'])}. Objective: "
                 f"`{obj}`. Target: new failures (fail at the chosen NFE, pass at NFE {cfg.baseline}) in at most "
                 f"{_pct(cfg.max_new_failure)} of {unit}, one-sided 95% bound.\n")
        L.append(_table(["", ""], [
            ["failure rate (scored patches)", f"{_pct(rec['failure_rate'])} (95% CI {_pct(rec['failure_lo'])}–{_pct(rec['failure_hi'])})"],
            [f"fixed NFE {cfg.baseline} failure rate", _pct(reference["failure_rate"])],
            ["new failures", f"{rec['new_failures']} patches in {rec['harmed_groups']} families"],
            ["95% bound, share of patches", _pct(rec["new_patch_ub"])],
            ["95% bound, share of families (exact)", _pct(rec["new_failure_ub"])],
            ["saved, eager (no switch cost)", _pct(rec["saved_eager"])],
            [f"saved, switch cost x{_f(cfg.switch_factor, 0)}", f"{_pct(rec['saved_optimized'])} (95% CI {_pct(rec['saved_optimized_lo'])}–{_pct(rec['saved_optimized_hi'])})"],
            ["switches per utterance", _f(rec["switches_per_utterance"], 1)],
            ["fallback rate / coverage", f"{_pct(rec['fallback_rate'])} / {_pct(rec['coverage'])}"],
            ["chosen NFE counts", ", ".join(f"{k}: {v}" for k, v in rec["nfe_counts"].items())],
        ]))
    L.append("\n`policy.json` thresholds are in the model's raw output space (the calibrated tau mapped back "
             "through the calibrator), so the predictor applies them to its raw sigmoid outputs:\n")
    L.append(_table(["NFE"] + [str(x) for x in b], [["raw threshold"] + [_f(t, 4) for t in record["raw_thresholds"]]]))
    L.append("\nA raw threshold of 1.0 turns that budget off in practice.")
    if patch:
        L.append(f"\n`selection` in `policy.json`: rule `{record['rule']}`, `lookahead_patches` "
                 f"{record['lookahead_patches']}. The predictor ignores this block until it implements the schedule.")

    L.append(f"\n## Tradeoff for `{record['selected'] or record['method'] + '__' + record['scope']}`\n")
    L.append(f"Pareto front over every schedule and tau (lower failure, more `{obj}`). Full sweep: "
             "`<method>__<scope>/sweep.csv`.\n")
    seen, rows = set(), []
    for r in sorted(pareto_rows, key=lambda r: (r[obj], r["tau"])):
        sig = (r["lookahead"], r["failure_rate"], r[obj])
        if sig in seen:
            continue
        seen.add(sig)
        rows.append([_sched(r), _f(r["tau"]), _pct(r["failure_rate"]), str(r["new_failures"]),
                     _pct(r[ub]), _pct(r[obj]), _f(r["switches_per_utterance"], 1),
                     _pct(r["fallback_rate"])])
    L.append(_table(["schedule", "tau", "failure", "new", "new (95% UB)", "saved", "switches/utt", "fallback"],
                    rows[:30]))

    L.append("\n## How to read this\n")
    L.append("- Every number comes from cross-fitted (out-of-fold) probabilities, split by prompt family. The "
             "threshold and schedule are still tuned on the same families, so expect held-out results to be a "
             "little worse. Nishant's held-out comparison is the final check.")
    L.append("- Intervals resample families, not patches, because patches of one family are not independent. A "
             "bootstrap bound is 0 when no failure is seen, so the family bound is exact (Clopper-Pearson) and the "
             "patch bound is floored at the exact zero-failure bound for the family count.")
    if patch:
        L.append("- Patch labels are counterfactual: each was measured from a fixed preceding state, changing only "
                 "that patch's NFE. The evaluation scores each patch's choice alone and cannot see how earlier "
                 "choices change later audio.")
        L.append(f"- Switch cost: {_f(cfg.switch_factor, 1)} x one patch at the new NFE (optimized path, "
                 "gpu-executor/docs/design/mixed-nfe-kv-cache.md). The eager column has no switch cost.")
    L.append("- Unknown labels never count as a pass or a fail; `coverage` is the share of patches scored.")
    for c in prov.get("caveats", []):
        L.append(f"- {c}")
    return "\n".join(L) + "\n"
