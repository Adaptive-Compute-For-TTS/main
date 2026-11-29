"""Run the existing CPU MLP and feature ablations, export artifacts, and audit outcomes.

Real runs require an explicit approved label protocol. --synthetic-smoke exercises
the pipeline only: it cannot select a final model or produce a serving policy.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

import numpy as np
import torch
from torch import nn

from experiments.ablation_data import SPLITS
from experiments.ablation_train import DEFAULT_THRESHOLDS, SplitArrays, brier, fit_standardizer, train_mlp
from experiments.feature_ablation import DEFAULT_SPECS
from experiments.feature_bundle import load_features, save_features, vector
from experiments.feature_sets import BASE_FITTERS, build, with_static_embeddings
from features.embeddings import StaticEmbeddings
from training.contracts import CANDIDATE_NFES, EXPERIMENT_SCHEMA_VERSION, FEATURE_SCHEMA_VERSION
from training.evaluate import compare_fixed_nfe, per_budget_metrics
from training.targets import build_targets, read_observations
from training.train import TrainingConfig, fit, prepare_data, save_artifacts

SMOKE_PROTOCOL = "synthetic-smoke-only-v1"


def synthetic_observations(families=24):
    """Artificial fixtures, explicitly unrelated to actual audio quality."""
    rows = []
    for family in range(families):
        for variant in range(2):
            prompt = f"synthetic-p{family}-{variant}"
            text = ("Synthetic " + "word " * (family % 10 + 1)
                    + (f"NASA 12.5, item {variant}!" if family % 2 else f"plain item {variant}.")
                    + f" Fixture family {family}.")
            for patch in range(2):
                comparison = f"{prompt}:patch-{patch}"
                minimum = (4, 8, 16, 32)[(family + variant + patch) % 4]
                for nfe in (4, 8, 16, 32):
                    rows.append({
                        "schema_version": EXPERIMENT_SCHEMA_VERSION,
                        "feature_schema_version": FEATURE_SCHEMA_VERSION,
                        "record_status": "measured", "experiment_id": "synthetic-smoke-only",
                        "comparison_id": comparison, "prompt_id": prompt,
                        "prompt_family_id": f"synthetic-family-{family}", "speaker_id": "synthetic-speaker",
                        "text": text, "patch_id": comparison, "patch_index": patch,
                        "nfe": nfe, "seed": 42, "checkpoint_id": "synthetic-no-audio-model",
                        "conditioning_id": "synthetic-conditioning", "solver": "synthetic-only",
                        "anchor_state_hash": f"synthetic-state-{comparison}",
                        "noise_hash": f"synthetic-noise-{comparison}",
                        "quality_measurements": {}, "quality_pass": nfe >= minimum,
                        "label_protocol": SMOKE_PROTOCOL, "audio_valid": True,
                        "not_truncated": True, "counterfactual_reviewed": True,
                    })
    return rows


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _numpy_probabilities(weights, x):
    h = np.asarray(x, dtype=np.float64)
    for i, (w, bias) in enumerate(weights):
        h = h @ w + bias
        if i < len(weights) - 1:
            h = np.maximum(h, 0)
    return 1 / (1 + np.exp(-np.clip(h, -700, 700)))


def _weights(model):
    return [(layer.weight.detach().cpu().numpy().T.copy(), layer.bias.detach().cpu().numpy().copy())
            for layer in model.network if isinstance(layer, nn.Linear)]


def _timing(fn, repeats):
    for _ in range(10):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return {"median_ms": statistics.median(times), "p95_ms": float(np.quantile(times, .95)),
            "repeats": repeats}


def profile(model, fitted, examples, mean, std, repeats=200):
    """Warm, batch-one CPU times; inputs cycle through the supplied prompt examples."""
    weights = _weights(model)
    examples = list(examples)
    counter = iter(range(10**9))

    def next_example():
        return examples[next(counter) % len(examples)]

    cached = [np.append(fitted(e.text), float(e.patch_index)) for e in examples]
    x = torch.tensor((cached[0] - mean) / std, dtype=torch.float32)

    def full_numpy():
        e = next_example()
        return _numpy_probabilities(weights, vector(fitted, e.text, e.patch_index, mean, std))

    with torch.inference_mode():
        return {
            "feature_extraction": _timing(lambda: fitted(next_example().text), repeats),
            "torch_forward": _timing(lambda: model(x), repeats),
            "numpy_forward": _timing(lambda: _numpy_probabilities(weights, x.numpy()), repeats),
            "numpy_cached_text_plus_normalization": _timing(
                lambda: _numpy_probabilities(weights, (cached[next(counter) % len(cached)] - mean) / std), repeats),
            "numpy_features_normalization_forward": _timing(full_numpy, repeats),
        }


def validation_choice(probabilities, arrays, columns, budgets, fixed_nfe, fallback_nfe):
    """Diagnostic threshold search; unknown outcomes cannot improve a candidate's rank."""
    p = probabilities[:, columns]
    y, mask = arrays.tensors()[1:]
    choices = []
    for threshold in DEFAULT_THRESHOLDS:
        metrics = compare_fixed_nfe(p, y[:, columns], mask[:, columns], fixed_nfe=fixed_nfe,
                                   threshold=threshold, fallback_nfe=fallback_nfe, budgets=budgets)
        if (metrics["paired_coverage"] == 1.0
                and metrics["adaptive_pass_rate"] >= metrics["fixed_pass_rate"]):
            choices.append({"threshold": threshold, **metrics})
    return min(choices, key=lambda m: (m["adaptive_mean_nfe"], -m["threshold"])) if choices else None


def _selection(p, examples, columns, budgets, fixed_nfe, fallback_nfe, threshold):
    """Per-comparison audit. Unknown labels are reported separately from failures."""
    if threshold is None:
        return {"status": "no_validation_policy", "paired_coverage": 0.0}, []
    p = p[:, columns].numpy()
    records = []
    fixed_column = CANDIDATE_NFES.index(fixed_nfe)
    for probability, example in zip(p, examples):
        confident = [b for b, value in zip(budgets, probability) if value >= threshold]
        chosen = confident[0] if confident else fallback_nfe
        column = CANDIDATE_NFES.index(chosen)
        outcome = bool(example.targets[column]) if example.mask[column] else None
        fixed = bool(example.targets[fixed_column]) if example.mask[fixed_column] else None
        records.append({"comparison_id": example.comparison_id, "prompt_id": example.prompt_id,
                        "prompt_family_id": example.prompt_family_id, "patch_index": example.patch_index,
                        "text": example.text, "chosen_nfe": chosen, "quality_pass": outcome,
                        "fixed_quality_pass": fixed, "fallback": not confident})
    paired = [r for r in records if r["quality_pass"] is not None and r["fixed_quality_pass"] is not None]
    mean_nfe = statistics.fmean(r["chosen_nfe"] for r in records)
    return {
        "threshold": threshold, "examples": len(records), "paired_observed": len(paired),
        "paired_coverage": len(paired) / len(records),
        "adaptive_failures": sum(not r["quality_pass"] for r in paired),
        "fixed_failures": sum(not r["fixed_quality_pass"] for r in paired),
        "new_quality_failures": sum(r["fixed_quality_pass"] and not r["quality_pass"] for r in paired),
        "unknown_selected_outcomes": sum(r["quality_pass"] is None for r in records),
        "fallback_frequency": statistics.fmean(r["fallback"] for r in records),
        "adaptive_failure_rate": statistics.fmean(not r["quality_pass"] for r in paired) if paired else None,
        "fixed_failure_rate": statistics.fmean(not r["fixed_quality_pass"] for r in paired) if paired else None,
        "mean_nfe": mean_nfe, "nfe_saved_fraction": 1 - mean_nfe / fixed_nfe,
        "cost_semantics": "NFE proxy only; excludes switching costs and is not GPU speedup",
    }, records


def failure_analysis(records):
    """Stratify paired failures and unknown outcomes without relabeling missing data."""
    output = {}
    for axis in ("prompt_family_id", "chosen_nfe", "word_count_bucket"):
        groups = {}
        for row in records:
            words = len(row["text"].split())
            key = str(row[axis]) if axis != "word_count_bucket" else (
                "0-8" if words <= 8 else "9-24" if words < 25 else "25+")
            group = groups.setdefault(key, {"total": 0, "paired": 0, "failures": 0,
                                             "new_failures": 0, "unknown_selected": 0})
            group["total"] += 1
            group["unknown_selected"] += row["quality_pass"] is None
            if row["quality_pass"] is not None and row["fixed_quality_pass"] is not None:
                group["paired"] += 1
                group["failures"] += not row["quality_pass"]
                group["new_failures"] += row["fixed_quality_pass"] and not row["quality_pass"]
        output[axis] = groups
    return output


def _export_variant(model, fitted, mean, std, data, config, directory, history, smoke):
    directory.mkdir(parents=True)
    layers = [m for m in model.network if isinstance(m, nn.Linear)]
    metadata = {
        "schema_version": 1, "model_type": "mlp_npz", "model_version": directory.name,
        "prediction_unit": "audio_patch", "deployment_ready": False, "synthetic": smoke,
        "output_semantics": "independent_pass_probabilities", "budgets": list(data.budgets),
        "feature_names": [*fitted.names, "patch_index"], "feature_spec": fitted.spec,
        "model_config": {"input_dim": layers[0].in_features, "num_budgets": layers[-1].out_features,
                         "hidden_dims": [m.out_features for m in layers[:-1]],
                         "dropout": next(m.p for m in model.network if isinstance(m, nn.Dropout))},
        "source_schema_version": EXPERIMENT_SCHEMA_VERSION,
        "label_protocol": data.label_protocol, "source_sha256": data.source_sha256,
        "split_assignments": data.assignments, "training_config": asdict(config), "history": history,
        "best_epoch": min(history, key=lambda row: row["val_loss"])["epoch"],
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__},
    }
    preprocessing = {"extractor": "frozen-text-ablation-plus-patch-index-v1",
                     "feature_names": metadata["feature_names"], "mean": mean.tolist(), "std": std.tolist(),
                     "fit_split": "train", "fit_comparison_ids": [e.comparison_id for e in data.datasets["train"].examples],
                     "feature_state": "feature_state.json", "feature_arrays": "feature_arrays.npz"}
    _json(directory / "metadata.json", metadata)
    _json(directory / "preprocessing.json", preprocessing)
    torch.save({"model_state_dict": model.state_dict(), "metadata": metadata,
                "preprocessing": preprocessing}, directory / "checkpoint.pt")
    arrays = {f"{prefix}{i}": value for i, pair in enumerate(_weights(model))
              for prefix, value in zip(("W", "b"), pair)}
    np.savez(directory / "model.npz", **arrays)


def run_experiment(rows, output, *, approved_protocol=None, smoke=False, specs=DEFAULT_SPECS,
                   seeds=(42, 43, 44), config=TrainingConfig(), split_seed=42,
                   fixed_nfe=32, fallback_nfe=32, base_fitters=BASE_FITTERS, profile_repeats=200):
    if not seeds or len(set(seeds)) != len(seeds) or not specs or len(set(specs)) != len(specs):
        raise ValueError("Provide nonempty, unique seeds and feature specs")
    if profile_repeats < 1:
        raise ValueError("profile_repeats must be positive")
    protocols = {r.get("label_protocol") for r in rows if r.get("quality_pass") is not None}
    if smoke:
        if protocols != {SMOKE_PROTOCOL}:
            raise ValueError("Synthetic smoke mode accepts only its own synthetic fixtures")
    elif (not approved_protocol or protocols != {approved_protocol}
          or any(word in approved_protocol.lower() for word in
                 ("unapproved", "pending", "tbd", "synthetic", "unit-test", "provisional", "legacy"))):
        raise ValueError("Supply the exact team-approved protocol for reviewed patch-nfe-v2 labels")
    data = prepare_data(build_targets(rows), seed=split_seed)
    examples = {s: data.datasets[s].examples for s in SPLITS}
    support = {s: {str(b): sum(e.mask[i] for e in examples[s]) for i, b in enumerate(data.budgets)} for s in SPLITS}
    # Eligibility depends only on train/validation support, never test outcomes.
    columns = [i for i, b in enumerate(data.budgets)
               if support["train"][str(b)] and support["val"][str(b)]]
    budgets = tuple(data.budgets[i] for i in columns)
    if fixed_nfe not in budgets or fallback_nfe not in budgets:
        raise ValueError("Fixed and fallback budgets need observed train and validation labels")
    output = Path(output)
    if output.exists():
        raise ValueError("Use a new output directory; existing experiments are never overwritten")
    # Fit every transform before writing anything so invalid specs fail cleanly.
    train_texts = list(dict.fromkeys(e.text for e in examples["train"]))
    fitters = [(spec, build(spec, base_fitters)(train_texts)) for spec in specs]
    for _, fitted in fitters:
        if fitted.state is None:
            raise ValueError("All features must export a frozen inference recipe")
    output.mkdir(parents=True)
    _json(output / "split_assignments.json", data.assignments)
    if smoke:
        with (output / "synthetic-fixtures.jsonl").open("w", encoding="utf-8") as fp:
            fp.writelines(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    candidates = []
    for number, (spec, fitted) in enumerate(fitters):
        raw = {s: np.stack([np.append(fitted(e.text), float(e.patch_index)) for e in examples[s]]) for s in SPLITS}
        mean, std = fit_standardizer(raw["train"])
        arrays = {s: SplitArrays((raw[s] - mean) / std,
                                np.array([e.targets for e in examples[s]]),
                                np.array([e.mask for e in examples[s]])) for s in SPLITS}
        for seed in seeds:
            current = replace(config, seed=seed)
            directory = output / f"variant-{number}-seed-{seed}"
            if spec == "text5":
                result = fit(data, current, device="cpu")
                model, history = result.model, result.history
                # Preserve the canonical six-input exporter used by Tony's loader.
                mean, std = np.asarray(data.normalizer.mean), np.asarray(data.normalizer.std)
                arrays = {s: replace(arrays[s], x=(raw[s] - mean) / std) for s in SPLITS}
                save_artifacts(result, data, current, directory, model_version=directory.name,
                               experiment_config={"feature_spec": spec, "synthetic": smoke,
                                                  "selection_eligible_budgets": list(budgets)})
            else:
                history = []
                model = train_mlp(arrays["train"], arrays["val"], current, history=history)
                _export_variant(model, fitted, mean, std, data, current, directory, history, smoke)
            save_features(fitted, directory)
            # Check the serialized feature state, preprocessing and NPZ math, not just memory objects.
            restored = load_features(directory)
            restored_x = np.stack([vector(restored, e.text, e.patch_index, mean, std) for e in examples["val"]])
            np.testing.assert_allclose(restored_x, arrays["val"].x, rtol=1e-10, atol=1e-10)
            with np.load(directory / "model.npz", allow_pickle=False) as z:
                restored_weights = [(z[f"W{i}"], z[f"b{i}"]) for i in range(3)]
            with torch.inference_mode():
                p_val = model(arrays["val"].tensors()[0]).sigmoid()
            np.testing.assert_allclose(_numpy_probabilities(restored_weights, restored_x), p_val.numpy(), rtol=1e-5, atol=1e-6)
            choice = validation_choice(p_val, arrays["val"], columns, budgets, fixed_nfe, fallback_nfe)
            # Profile on validation prompts; test results cannot influence ranking.
            timing = profile(model, restored, examples["val"], mean, std, profile_repeats)
            candidates.append({"spec": spec, "seed": seed, "directory": directory.name,
                               "validation_brier": brier(p_val, arrays["val"], data.budgets),
                               "validation_choice": choice, "timing": timing,
                               "best_epoch": min(history, key=lambda r: r["val_loss"])["epoch"],
                               "model": model, "arrays": arrays})
    # Choose a feature configuration on mean validation cost across all seeds.
    eligible = []
    for spec in specs:
        group = [c for c in candidates if c["spec"] == spec]
        if all(c["validation_choice"] is not None for c in group):
            eligible.append((statistics.fmean(c["validation_choice"]["adaptive_mean_nfe"] for c in group),
                             statistics.fmean(c["validation_brier"] for c in group),
                             statistics.fmean(c["timing"]["numpy_features_normalization_forward"]["median_ms"] for c in group), spec))
    feature_choice = min(eligible)[-1] if eligible else None
    chosen = min((c for c in candidates if c["spec"] == feature_choice),
                 key=lambda c: (c["validation_brier"], c["seed"]), default=None)
    # Freeze model/threshold choices before reading any test outcomes below.
    for candidate in candidates:
        model, arrays = candidate.pop("model"), candidate.pop("arrays")
        directory = output / candidate["directory"]
        predictions = []
        for split in ("val", "test"):
            with torch.inference_mode():
                p = model(arrays[split].tensors()[0]).sigmoid()
            for e, probability in zip(examples[split], p.tolist()):
                for i, nfe in enumerate(data.budgets):
                    predictions.append({"split": split, "comparison_id": e.comparison_id,
                                        "prompt_id": e.prompt_id, "prompt_family_id": e.prompt_family_id,
                                        "patch_index": e.patch_index, "nfe": nfe, "probability": probability[i],
                                        "quality_pass": e.targets[i] if e.mask[i] else "", "observed": e.mask[i]})
            if split == "test":
                candidate["test_brier"] = brier(p, arrays[split], data.budgets)
                candidate["per_budget_test"] = per_budget_metrics(p, *arrays[split].tensors()[1:], data.budgets)
                threshold = (candidate["validation_choice"] or {}).get("threshold")
                candidate["test_selection"], failures = _selection(
                    p, examples[split], columns, budgets, fixed_nfe, fallback_nfe, threshold)
                candidate["failure_analysis"] = failure_analysis(failures)
                audit_fields = ["comparison_id", "prompt_id", "prompt_family_id", "patch_index", "text",
                                "chosen_nfe", "quality_pass", "fixed_quality_pass", "fallback"]
                _csv(directory / "selection_audit.csv", failures, audit_fields)
                _csv(directory / "failure_cases.csv", [r for r in failures if r["quality_pass"] is not True], audit_fields)
        _csv(directory / "predictions.csv", predictions,
             ["split", "comparison_id", "prompt_id", "prompt_family_id", "patch_index", "nfe", "probability", "quality_pass", "observed"])
        _json(directory / "evaluation.json", candidate)
        checksums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.iterdir()) if p.is_file()}
        _json(directory / "sha256.json", checksums)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    source_root = Path(__file__).resolve().parents[1]
    source_files = [p for folder in ("features", "models", "training", "experiments")
                    for p in (source_root / folder).glob("*.py")]
    source_files += [source_root / "requirements-cpu.txt"]
    source_hashes = {p.relative_to(source_root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(source_files)}
    _json(output / "source_files_sha256.json", source_hashes)
    report = {
        "synthetic": smoke, "conclusive": False, "deployment_ready": False,
        "status": "synthetic_pipeline_check_only" if smoke else "reviewed_data_experiment_requires_team_review",
        "selected_model": None if smoke or chosen is None else chosen["directory"],
        "validation_candidate": None if chosen is None else chosen["directory"],
        "selection_rule": "validation mean NFE across seeds, then Brier, then CPU overhead; test never ranks models",
        "label_protocol": data.label_protocol, "source_sha256": data.source_sha256,
        "source_revision": revision.stdout.strip(), "working_tree_diff_sha256": hashlib.sha256(
            subprocess.run(["git", "diff", "HEAD"], capture_output=True, check=False).stdout).hexdigest(),
        "source_files_sha256": source_hashes,
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu": {"processor": platform.processor(), "logical_cpus": os.cpu_count(),
                "torch_threads": torch.get_num_threads()},
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__},
        "installed_packages": {d.metadata["Name"]: d.version for d in distributions()},
        "training_config": asdict(config), "seeds": list(seeds), "split_seed": split_seed,
        "examples": {s: len(examples[s]) for s in SPLITS}, "observed_per_budget": support,
        "model_budgets": list(data.budgets), "selection_eligible_budgets": list(budgets),
        "fixed_nfe": fixed_nfe, "fallback_nfe": fallback_nfe, "candidates": candidates,
        "limitations": ["Synthetic outcomes are artificial, not audio-quality evidence"] if smoke else [],
    }
    report["limitations"] += ["Thresholds are diagnostic validation choices, not Eric's approved calibration",
                              "NFE savings are a compute proxy; no GPU or end-to-end latency measured",
                              "Counterfactual patch labels do not measure error propagation in adaptive trajectories",
                              "Feature variants require their frozen extractor recipe in inference"]
    _json(output / "report.json", report)
    (output / "REPORT.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def to_markdown(report):
    lines = ["# Predictor training experiment", "", f"Status: **{report['status']}**. Deployment ready: **false**.",
             "Synthetic runs cannot select a final model." if report["synthetic"] else "Selected candidate requires team quality and policy review.",
             "", f"Label protocol: `{report['label_protocol']}`. Source hash: `{report['source_sha256']}`.",
             f"Examples (train/val/test): {report['examples']}. Selectable budgets: {report['selection_eligible_budgets']}.", "",
             "| Features | Seed | Val Brier | Test Brier | Test new failures / paired | NFE saved (proxy) | Full NumPy p50 / p95 ms |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for c in report["candidates"]:
        s, timing = c["test_selection"], c["timing"]["numpy_features_normalization_forward"]
        failures = f"{s['new_quality_failures']} / {s['paired_observed']}" if "paired_observed" in s else "no val policy"
        savings = f"{s['nfe_saved_fraction']:.1%}" if "nfe_saved_fraction" in s else "n/a"
        lines.append(f"| {c['spec']} | {c['seed']} | {c['validation_brier']:.4f} | {c['test_brier']:.4f} | {failures} | {savings} | {timing['median_ms']:.4f} / {timing['p95_ms']:.4f} |")
    lines += ["", "All nine heads are exported; budgets with no training/validation support are excluded from selection.",
              "Each candidate has a checkpoint, NPZ weights, frozen feature state, preprocessing, predictions,",
              "selection/failure CSVs, per-budget metrics, timing results and file hashes.", "", "## Limits", ""]
    lines += [f"- {item}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--observations", type=Path)
    source.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--approved-protocol")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--features", default=",".join(DEFAULT_SPECS))
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--fixed-nfe", type=int, default=32)
    parser.add_argument("--fallback-nfe", type=int, default=32)
    parser.add_argument("--profile-repeats", type=int, default=200)
    parser.add_argument("--static-embeddings", action="append", default=[], metavar="NAME=DIR")
    args = parser.parse_args(argv)
    embeddings = {}
    for entry in args.static_embeddings:
        name, separator, directory = entry.partition("=")
        if not separator or not name or name in embeddings:
            parser.error("Use a unique --static-embeddings NAME=DIR")
        embeddings[name] = StaticEmbeddings.load(directory, name=name)
    report = run_experiment(
        synthetic_observations() if args.synthetic_smoke else read_observations(args.observations), args.output,
        approved_protocol=args.approved_protocol, smoke=args.synthetic_smoke,
        specs=tuple(s.strip() for s in args.features.split(",")),
        seeds=tuple(int(s) for s in args.seeds.split(",")), config=TrainingConfig(epochs=args.epochs),
        split_seed=args.split_seed, profile_repeats=args.profile_repeats,
        fixed_nfe=args.fixed_nfe, fallback_nfe=args.fallback_nfe,
        base_fitters=with_static_embeddings(embeddings))
    print(to_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
