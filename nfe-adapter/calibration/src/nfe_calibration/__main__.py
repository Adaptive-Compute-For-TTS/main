"""CLI.

    python -m nfe_calibration labels --clips CLIPS_CSV --out LABELS_CSV         # provisional labels
    python -m nfe_calibration run --predictions PREDS_CSV --out runs/NAME [options]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from nfe_calibration.calibrators import METHODS, SCOPES
from nfe_calibration.data import load_predictions
from nfe_calibration.labels import LabelRule, load_clips, make_labels, write_labels
from nfe_calibration.policy import DEFAULT_SWITCH_FACTOR
from nfe_calibration.runner import RunConfig, run
from nfe_calibration.sweep import DEFAULT_LOOKAHEADS, OBJECTIVES


def _git_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).parent, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True,
                               cwd=Path(__file__).parent, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001  not in a git checkout
        return "unknown"


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nfe_calibration", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    lb = sub.add_parser("labels", help="build PROVISIONAL pass/fail labels from a sweep's clips.csv")
    lb.add_argument("--clips", required=True, help="quality-evals/speaker_sim/results/watai_exp/clips.csv")
    lb.add_argument("--out", required=True)
    lb.add_argument("--run-id", default="xvector_4090")
    lb.add_argument("--lengths", default="short,medium", help="length buckets to keep")
    lb.add_argument("--wer-margin", type=float, default=0.05)
    lb.add_argument("--sim-margin", type=float, default=0.02)
    lb.add_argument("--reference-nfe", type=int, default=None)

    rn = sub.add_parser("run", help="calibrate, sweep thresholds, write policy.json and report.md")
    rn.add_argument("--predictions", required=True,
                    help="CSV: prompt_id,seed,nfe,p_pass,label [+ prompt_family_id, speaker_id, patch_index]")
    rn.add_argument("--out", required=True)
    rn.add_argument("--budgets", type=_ints, default=None, help="comma-separated subset, e.g. 4,8,16,32")
    rn.add_argument("--fallback", type=int, default=32)
    rn.add_argument("--baseline", type=int, default=None, help="fixed NFE that runs today; savings and excess failure are measured against it (default: largest budget)")
    rn.add_argument("--methods", default=",".join(METHODS))
    rn.add_argument("--scopes", default=",".join(SCOPES))
    rn.add_argument("--max-new-failure", type=float, default=0.02,
                    help="target for the exact 95%% upper bound on the share of prompts with a new failure")
    rn.add_argument("--lookaheads", type=_ints, default=list(DEFAULT_LOOKAHEADS),
                    help="schedules to sweep, comma-separated; 1 = independent per-patch rule")
    rn.add_argument("--switch-factor", type=float, default=DEFAULT_SWITCH_FACTOR,
                    help="cost of one NFE switch, as a multiple of one patch at the new NFE (0 = eager path)")
    rn.add_argument("--objective", choices=OBJECTIVES, default="saved_optimized")
    rn.add_argument("--bound", choices=("auto", "family", "patch"), default="auto",
                    help="quality bar unit: share of families with any new failure (strict) or share of patches")
    rn.add_argument("--folds", type=int, default=6)
    rn.add_argument("--seed", type=int, default=0)
    rn.add_argument("--n-boot", type=int, default=2000)
    rn.add_argument("--policy-version", default="calib-v0")
    rn.add_argument("--max-text-chars", type=int, default=1000)
    rn.add_argument("--provenance", default=None, help="JSON file merged into the record (data, model, labels)")

    a = ap.parse_args(argv)
    if a.cmd == "labels":
        rule = LabelRule(a.wer_margin, a.sim_margin, a.reference_nfe)
        labels = make_labels(load_clips(a.clips, a.run_id, a.lengths.split(",")), rule)
        write_labels(a.out, labels)
        n_fail = sum(1 - r["label"] for r in labels)
        print(f"{len(labels)} labels ({n_fail} fail) -> {a.out}\n{rule.describe()}")
        return 0

    preds = load_predictions(a.predictions, a.budgets)
    prov = {"predictions": str(a.predictions), "git": _git_sha(), "argv": sys.argv[1:] if argv is None else list(argv)}
    if a.provenance:
        prov.update(json.loads(Path(a.provenance).read_text(encoding="utf-8")))
    cfg = RunConfig(
        methods=tuple(a.methods.split(",")), scopes=tuple(a.scopes.split(",")),
        fallback_nfe=a.fallback, baseline_nfe=a.baseline, max_new_failure=a.max_new_failure,
        lookaheads=tuple(a.lookaheads), switch_factor=a.switch_factor, objective=a.objective,
        bound=a.bound,
        folds=a.folds, seed=a.seed, n_boot=a.n_boot, policy_version=a.policy_version,
        max_text_chars=a.max_text_chars, provenance=prov,
    )
    rec = run(preds, cfg, a.out)
    exp = rec["expected"] or {}
    print(f"{rec['decision']} ({rec['unit']}): {rec['selected']} lookahead={rec['lookahead_patches']} "
          f"tau={rec['tau_calibrated']} failure={exp.get('failure_rate')} saved={exp.get(a.objective)} "
          f"-> {a.out}/policy.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
