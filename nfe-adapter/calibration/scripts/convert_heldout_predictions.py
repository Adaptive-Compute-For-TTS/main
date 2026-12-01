#!/usr/bin/env python3
"""Convert the training side's held-family predictions into this package's input CSV.

Source: `all_heldout_predictions` in a `held_family_error_analysis.json` from
nfe-predictor-training (branch rababb/feature/nfe-predictor-training,
docs/results/patch_state_demo_<date>/evidence/). Each source row is one known label with the
pass probability that a model trained WITHOUT that prompt family gave it:

    {"prompt_family_id", "prompt_id", "seed", "patch_index", "nfe", "pass_probability", "quality_pass", ...}

A patch context is (prompt_family_id, prompt_id, seed, patch_index). The selection rule needs a
probability for every budget, but the source only stores probabilities where a label exists. By
default, contexts without a probability for every budget in --budgets are dropped and listed.

Each context is an **isolated intervention**: one patch changes NFE and the patches around it stay
at the reference NFE. So each context becomes its own one-patch utterance (`speaker_id` =
"isolated-s<seed>-i<patch_index>"), and no NFE switches are counted between contexts.

Usage (from nfe-adapter/calibration):
    git show origin/rababb/feature/nfe-predictor-training:nfe-predictor-training/docs/results/\
patch_state_demo_2026_11_30/evidence/held_family_error_analysis.json > runs/heldout.json
    python scripts/convert_heldout_predictions.py --source runs/heldout.json --out runs/predictions.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def convert(source: Path, out: Path, budgets: list[int]) -> dict:
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = data["all_heldout_predictions"]
    ctx: dict[tuple, dict[int, tuple[float, int]]] = defaultdict(dict)
    for r in rows:
        key = (r["prompt_family_id"], r["prompt_id"], int(r["seed"]), int(r["patch_index"]))
        nfe = int(r["nfe"])
        if nfe in ctx[key]:
            raise ValueError(f"duplicate prediction for {key} at NFE {nfe}")
        ctx[key][nfe] = (float(r["pass_probability"]), int(bool(r["quality_pass"])))
    kept = {k: v for k, v in ctx.items() if all(b in v for b in budgets)}
    dropped = {f"{k[1]} seed {k[2]} patch {k[3]}": sorted(v) for k, v in ctx.items() if k not in kept}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt_family_id", "prompt_id", "speaker_id", "seed", "patch_index", "nfe", "p_pass", "label"])
        for (fam, pid, seed, pidx), v in sorted(kept.items()):
            for b in budgets:
                p, y = v[b]
                w.writerow([fam, pid, f"isolated-s{seed}-i{pidx}", seed, pidx, b, f"{p:.6f}", y])
    return {
        "source_rows": len(rows),
        "contexts": len(ctx),
        "kept_contexts": len(kept),
        "kept_families": len({k[0] for k in kept}),
        "dropped_contexts_with_budgets_present": dropped,
        "scope": data.get("scope"),
        "source_sha256": data.get("source_sha256"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--budgets", default="4,8,16,32")
    a = ap.parse_args()
    info = convert(a.source, a.out, [int(x) for x in a.budgets.split(",")])
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
