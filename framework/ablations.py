"""Experiments as data + one runner. A study is a list of Exp (see
studies/example.py); helpers build the list:

    grid(LGBMBaseline, num_leaves=[7, 31], learning_rate=[0.02, 0.1])  # every combination
    ablate(LGBMBaseline, base=["text5", "patch", "hidden"])            # leave one group out
    sweep(MLP, base={"hidden": 64, "lr": 1e-3}, lr=[1e-4, 1e-2])       # one knob at a time

Helpers return plain lists, so combine them with + or write your own.
"""

import itertools
import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from data import Dataset, split
from evaluate import evaluate_offline
from train import train

DEFAULT_FEATURES = ["text5", "patch"]
REPORT = ["mean_nfe", "false_accept", "brier", "oracle_mean_nfe", "best_fixed_nfe", "predict_ms"]


@dataclass
class Exp:
    name: str
    model: type             # class implementing interface.Model
    params: dict = field(default_factory=dict)            # -> model constructor, untouched
    features: list[str] = field(default_factory=lambda: list(DEFAULT_FEATURES))  # feature groups


def _name(model: type, params: dict, features: list[str]) -> str:
    p = ",".join(f"{k}={v}" for k, v in params.items())
    return model.__name__ + (f"[{p}]" if p else "") + "@" + "+".join(features)


def grid(model: type, features: list[list[str]] | None = None, **axes: list) -> list[Exp]:
    """Every combination of the axes, for each feature set."""
    keys = list(axes)
    out = []
    for fs in features or [DEFAULT_FEATURES]:
        for values in itertools.product(*(axes[k] for k in keys)):
            params = dict(zip(keys, values))
            out.append(Exp(_name(model, params, fs), model, params, list(fs)))
    return out


def ablate(model: type, base: list[str], params: dict | None = None) -> list[Exp]:
    """All groups, then each group left out once."""
    params = params or {}
    sets = [base] + [[g for g in base if g != drop] for drop in base]
    return [Exp(_name(model, params, fs), model, params, fs) for fs in sets if fs]


def sweep(model: type, base: dict, features: list[str] | None = None, **axes: list) -> list[Exp]:
    """Vary one knob at a time around `base`."""
    fs = list(features or DEFAULT_FEATURES)
    out = {}
    for key, values in axes.items():
        for v in values:
            params = {**base, key: v}
            name = _name(model, params, fs)
            out[name] = Exp(name, model, params, fs)
    return list(out.values())


def _git(*cmd: str) -> str:
    try:
        return subprocess.check_output(["git", *cmd], text=True, cwd=Path(__file__).parent).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(experiments: list[Exp], *, data: Dataset, name: str, out_dir: Path,
        seeds: list[int] = (0, 1, 2), target_false_accept: float = 0.05) -> pd.DataFrame:
    """experiments x seeds -> train -> evaluate -> out_dir/<name>_<time>/.

    Seed k gives the same split to every experiment, so comparisons are paired.
    """
    names = [e.name for e in experiments]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate experiment names: {sorted({n for n in names if names.count(n) > 1})}")

    out = Path(out_dir) / f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    (out / "study.json").write_text(json.dumps({
        "name": name, "seeds": list(seeds), "target_false_accept": target_false_accept,
        "dataset": {"name": data.name, "synthetic": data.synthetic, "rows": len(data.labels),
                    "groups": int(data.groups.nunique()), "budgets": data.budgets},
        "experiments": [{"name": e.name, "model": f"{e.model.__module__}.{e.model.__qualname__}",
                         "params": e.params, "features": e.features} for e in experiments],
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": _git("status", "--porcelain", "--untracked-files=no") != "",
    }, indent=2, default=str))
    if data.synthetic:
        print("NOTE: synthetic data, numbers are not results\n")

    w = max(len(n) for n in names)
    rows = []
    total = len(experiments) * len(seeds)
    for i, (exp, seed) in enumerate(itertools.product(experiments, seeds), start=1):
        sp = split(data, seed)
        model, fit_s = train(exp, data, sp, seed)
        metrics, predictions = evaluate_offline(model, data, sp, exp.features, target_false_accept)

        run_dir = out / exp.name / f"seed{seed}"
        run_dir.mkdir(parents=True)
        (run_dir / "metrics.json").write_text(json.dumps({**metrics, "fit_s": fit_s}, indent=2))
        predictions.to_csv(run_dir / "predictions.csv", index=False)
        model.save(run_dir)

        rows.append({"exp": exp.name, "seed": seed, **metrics, "fit_s": fit_s})
        print(f"[{i}/{total}] {exp.name:{w}s} seed{seed}  "
              + "  ".join(f"{k}={metrics[k]:.3f}" for k in REPORT[:3]))

    results = pd.DataFrame(rows)
    results.to_csv(out / "results.csv", index=False)
    summary = results.groupby("exp", sort=False)[REPORT + ["fit_s"]].agg(["mean", "std"])
    summary.to_csv(out / "summary.csv")

    print(f"\n{'exp':{w}s} " + " ".join(f"{k:>16s}" for k in REPORT))
    for exp_name, r in summary.iterrows():
        print(f"{exp_name:{w}s} " + " ".join(
            f"{r[(k, 'mean')]:8.3f}±{r[(k, 'std')]:<7.3f}" for k in REPORT))
    print(f"\nsaved {out}")
    return results
