"""Inspect frozen selector scores, fallback causes and indistinguishable labels.

This is a descriptive audit of existing reviews, not threshold calibration.
No weights, reviews or selector policy are changed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from training.predictor_bundle import PredictorBundle


def audit(bundle, observations):
    model = PredictorBundle(bundle)
    source = Path(observations)
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    contexts = {}
    for row in rows:
        contexts.setdefault(row["comparison_id"], row)
    decisions = []
    for key, row in sorted(contexts.items()):
        result = model.recommend(row["text"], row["patch_index"], experimental=True)
        decisions.append({"comparison_id": key, "prompt_id": row["prompt_id"],
                          "seed": row["seed"], "patch_index": row["patch_index"], **result})
    known = [row for row in rows if row["quality_pass"] is not None]
    grouped = defaultdict(list)
    for row in known:
        grouped[(row["text"], row["patch_index"], row["nfe"])].append(row)
    conflicts = []
    for (text, patch_index, nfe), group in grouped.items():
        if len({row["quality_pass"] for row in group}) > 1:
            conflicts.append({"text": text, "patch_index": patch_index, "nfe": nfe,
                              "reviews": [{"comparison_id": row["comparison_id"], "seed": row["seed"],
                                           "quality_pass": row["quality_pass"]} for row in group]})
    reviewed_nfe4 = []
    for row in known:
        if row["nfe"] == 4:
            reviewed_nfe4.append({"prompt_id": row["prompt_id"], "seed": row["seed"],
                                  "patch_index": row["patch_index"], "quality_pass": row["quality_pass"],
                                  **model.recommend(row["text"], row["patch_index"], experimental=True)})
    return {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "model_sha256": hashlib.sha256((Path(bundle) / "model.npz").read_bytes()).hexdigest(),
            "comparisons": len(decisions), "experimental_threshold": .95,
            "fallback_reason_counts": dict(Counter(row["reason"] for row in decisions)),
            "nfe_counts": dict(Counter(str(row["nfe"]) for row in decisions)),
            "reviewed_nfe4": reviewed_nfe4, "identical_input_conflicting_labels": conflicts,
            "decisions": decisions, "human_labels_created": 0,
            "threshold_calibrated": False,
            "interpretation": "Descriptive in-sample scores; not held-out quality validation. Identical model inputs can have different outcomes because causal state/noise are not inputs."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    result = audit(args.bundle, args.observations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(json.dumps({key: result[key] for key in ("comparisons", "fallback_reason_counts", "nfe_counts")}, indent=2))


if __name__ == "__main__":
    main()
