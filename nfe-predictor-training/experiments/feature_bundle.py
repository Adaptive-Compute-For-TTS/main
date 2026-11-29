"""Frozen feature recipes for experiments and inference; NumPy only, no refitting."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.feature_sets import FittedFeatures, build, rich_features
from features.embeddings import TokenMeanTable, WordPiece


def save_features(fitted: FittedFeatures, directory: Path) -> None:
    if fitted.state is None:
        raise ValueError("This feature fitter has no serializable frozen state")
    arrays = {}

    def encode(value):
        if isinstance(value, np.ndarray):
            key = f"array_{len(arrays)}"
            arrays[key] = value
            return {"array": key}
        if isinstance(value, dict):
            return {k: encode(v) for k, v in value.items()}
        if isinstance(value, list):
            return [encode(v) for v in value]
        return value

    recipe = {"schema_version": 1, "spec": fitted.spec, "names": list(fitted.names),
              "shipped_params": fitted.shipped_params, "state": encode(fitted.state)}
    # The parent run owns directory creation and refuses existing artifacts.
    (directory / "feature_state.json").write_text(
        json.dumps(recipe, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez(directory / "feature_arrays.npz", **arrays)


def load_features(directory: Path) -> FittedFeatures:
    directory = Path(directory)
    recipe = json.loads((directory / "feature_state.json").read_text(encoding="utf-8"))
    if recipe["schema_version"] != 1:
        raise ValueError("Unsupported feature recipe schema")
    with np.load(directory / "feature_arrays.npz", allow_pickle=False) as stored:
        arrays = {k: stored[k].copy() for k in stored.files}

    def decode(value):
        if isinstance(value, dict):
            if set(value) == {"array"}:
                array = arrays[value["array"]]
                if not np.isfinite(array).all():
                    raise ValueError("Non-finite fitted feature state")
                return array
            return {k: decode(v) for k, v in value.items()}
        if isinstance(value, list):
            return [decode(v) for v in value]
        return value

    state = decode(recipe["state"])

    def compile_transform(node):
        kind = node["kind"]
        if kind == "text5":
            return build("text5")([])
        if kind == "rich":
            return lambda text: np.asarray(rich_features(text), dtype=np.float64)
        if kind == "concat":
            parts = [compile_transform(p) for p in node["parts"]]
            return lambda text: np.concatenate([part(text) for part in parts])
        if kind == "pca":
            base = compile_transform(node["base"])
            if np.any(node["std"] <= 0):
                raise ValueError("PCA scales must be positive")
            return lambda text: ((base(text) - node["mean"]) / node["std"]) @ node["components"].T
        if kind == "token_mean":
            table = TokenMeanTable(WordPiece(**node["tokenizer"]), node["table"], node["empty"])
            def transform(text):
                value = table(text)
                norm = np.linalg.norm(value)
                return value / norm if node["normalize"] and norm else value
            return transform
        raise ValueError(f"Unknown feature recipe {kind!r}")

    return FittedFeatures(recipe["spec"], tuple(recipe["names"]),
                          compile_transform(state), recipe["shipped_params"], state=state)


def vector(fitted: FittedFeatures, text: str, patch_index: int, mean, std) -> np.ndarray:
    if type(patch_index) is not int or patch_index < 0:
        raise ValueError("patch_index must be a nonnegative integer")
    raw = np.append(fitted(text), float(patch_index))
    mean, std = np.asarray(mean), np.asarray(std)
    if mean.shape != raw.shape or std.shape != raw.shape or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Preprocessing does not match the feature recipe")
    result = (raw - mean) / std
    if not np.isfinite(result).all():
        raise ValueError("Non-finite feature vector")
    return result
