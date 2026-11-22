#!/usr/bin/env python3
"""STAND-IN predictor for the interim calibration run. Not the team's model.

Until Rababb and Shivani's MLP exists, this makes validation predictions in the same contract
(prompt_id,seed,nfe,p_pass,label) so the calibration pipeline can run end to end:

- features: text-only, available before generation (word/char/sentence counts, digits, acronyms,
  punctuation, and the prompt-set metadata flags)
- model: one L2 logistic regression per budget, so output i = P(pass at budgets[i]), like the
  predictor bundle's MLP head
- predictions are out-of-fold: K folds split by prompt, so no prompt is scored by a model that saw it

Usage (from nfe-adapter/calibration):
    python scripts/interim_standin.py \
        --labels runs/interim/labels.csv \
        --prompts ../../quality-evals/wer_cer/prompts/benchmark_prompts_v1.json \
        --out runs/interim/predictions.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

FEATURES = ("log_words", "log_chars", "sentences", "digits", "acronyms", "punct", "has_question",
            "has_exclamation", "has_quoted_speech", "has_non_ascii", "needs_normalization")


def text_features(p: dict) -> list[float]:
    t = p["text"]
    return [
        np.log1p(len(t.split())),
        np.log1p(len(t)),
        float(p.get("sentence_count", 1)),
        float(len(re.findall(r"\d", t))),
        float(len(re.findall(r"\b[A-Z]{2,}\b", t))),
        float(len(re.findall(r"[,;:()\-\"'!?.]", t))),
        float(bool(p.get("has_question"))),
        float(bool(p.get("has_exclamation"))),
        float(bool(p.get("has_quoted_speech"))),
        float(bool(p.get("has_non_ascii"))),
        float(bool(p.get("needs_normalization"))),
    ]


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float) -> np.ndarray:
    """Newton's method on mean log loss + l2/2 * ||w||^2 (bias not penalized). Returns [w..., b]."""
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    w = np.zeros(Xb.shape[1])
    reg = np.full(Xb.shape[1], l2)
    reg[-1] = 0.0
    def objective(v: np.ndarray) -> float:
        z = Xb @ v
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * np.sum(reg * v * v))

    obj = objective(w)
    for _ in range(200):
        q = 1.0 / (1.0 + np.exp(-(Xb @ w)))
        grad = Xb.T @ (q - y) / y.size + reg * w
        H = (Xb * (q * (1 - q))[:, None]).T @ Xb / y.size + np.diag(reg) + 1e-9 * np.eye(Xb.shape[1])
        step = np.linalg.solve(H, grad)
        t = 1.0  # backtracking line search
        while t > 1e-8 and objective(w - t * step) > obj - 1e-4 * t * float(grad @ step):
            t *= 0.5
        w = w - t * step
        new = objective(w)
        if abs(obj - new) < 1e-12 or np.max(np.abs(t * step)) < 1e-10:
            break
        obj = new
    return w


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    prompts = {p["id"]: p for p in json.loads(Path(a.prompts).read_text(encoding="utf-8"))}
    with open(a.labels, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = sorted({(r["prompt_id"], int(r["seed"])) for r in rows})
    budgets = sorted({int(r["nfe"]) for r in rows})
    lab = {(r["prompt_id"], int(r["seed"]), int(r["nfe"])): int(r["label"]) for r in rows}
    X = np.array([text_features(prompts[k[0]]) for k in keys])
    Y = np.array([[lab[(k[0], k[1], b)] for b in budgets] for k in keys], dtype=np.float64)

    pids = np.array(sorted({k[0] for k in keys}))
    perm = np.random.default_rng(a.seed).permutation(pids.size)
    fold_of = {pids[i]: r % a.folds for r, i in enumerate(perm)}
    folds = np.array([fold_of[k[0]] for k in keys])

    P = np.empty_like(Y)
    for f in range(a.folds):
        te, tr = folds == f, folds != f
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1.0
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        for j in range(len(budgets)):
            ytr = Y[tr, j]
            if ytr.min() == ytr.max():  # one class only: predict its smoothed rate
                P[te, j] = (ytr.sum() + 1) / (ytr.size + 2)
                continue
            w = fit_logreg(Xtr, ytr, a.l2)
            P[te, j] = 1.0 / (1.0 + np.exp(-(np.hstack([Xte, np.ones((te.sum(), 1))]) @ w)))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt_id", "seed", "nfe", "p_pass", "label"])
        for i, (pid, seed) in enumerate(keys):
            for j, b in enumerate(budgets):
                w.writerow([pid, seed, b, f"{P[i, j]:.6f}", int(Y[i, j])])
    print(f"{len(keys)} utterances x {len(budgets)} budgets, out-of-fold over {a.folds} prompt folds -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
