"""Automatic candidate-vs-reference audio metrics for patch labels, checked against listening.

Listening reviews fail low-NFE patches for intonation, tremor and voice changes that whole-utterance
ASR misses (csv10: NFE 4 fails 5 of 13 by ear, 0 of 66 by ASR). These metrics compare the candidate
with its reference from the changed patch onward, where the two first differ:

- `f0_rmse_st`: pitch-contour difference in semitones, on frames voiced in both (intonation).
- `f0_jitter_ratio`: frame-to-frame pitch wobble, candidate over reference (tremor).
- `voicing_mismatch`: share of frames voiced in one and not the other.
- `logmel_dist`: mean absolute log-mel difference (timbre and voice).
- `duration_ratio`: candidate over reference length of the whole utterance (pace).

Each metric is measured over a short window (the changed patch plus a little context) and over the
rest of the utterance. With `listening_pass` labels it reports each metric's AUC for separating fail
from pass. Metrics never become labels; they are for choosing an automatic check to validate.

numpy + soundfile only, to fit requirements-cpu.txt.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf

PATCH_SECONDS = 0.16
FRAME_S = 0.010
F0_MIN, F0_MAX = 60.0, 500.0
YIN_THRESHOLD = 0.15
METRICS = ("f0_rmse_st", "f0_jitter_ratio", "voicing_mismatch", "logmel_dist")


def _frames(x: np.ndarray, length: int, hop: int) -> np.ndarray:
    count = 1 + max(0, (len(x) - length) // hop)
    idx = np.arange(length)[None, :] + hop * np.arange(count)[:, None]
    return np.pad(x, (0, max(0, idx.max() + 1 - len(x))))[idx]


def f0_track(x: np.ndarray, sr: int) -> np.ndarray:
    """YIN pitch per 10 ms frame in Hz, 0 where unvoiced."""
    max_lag = int(sr / F0_MIN)
    min_lag = int(sr / F0_MAX)
    window = 2 * max_lag
    frames = _frames(x.astype(np.float64), window + max_lag, int(sr * FRAME_S))
    # Difference function d(tau) = sum (x_t - x_{t+tau})^2 over the first `window` samples, via FFT.
    n = 1 << int(np.ceil(np.log2(2 * (window + max_lag))))
    spec = np.fft.rfft(frames, n)
    acf = np.fft.irfft(spec * np.conj(np.fft.rfft(frames[:, :window], n)), n)[:, :max_lag + 1]
    sq = np.cumsum(frames ** 2, axis=1)
    energy0 = sq[:, window - 1]
    lags = np.arange(max_lag + 1)
    energy_tau = sq[:, lags + window - 1] - np.where(lags > 0, sq[:, np.maximum(lags - 1, 0)], 0.0)
    diff = energy0[:, None] + energy_tau - 2 * acf
    cmnd = np.ones_like(diff)
    running = np.cumsum(diff[:, 1:], axis=1)
    cmnd[:, 1:] = diff[:, 1:] * lags[1:] / np.maximum(running, 1e-12)
    f0 = np.zeros(len(frames))
    loud = energy0 > 1e-4 * window * max(float(np.max(x ** 2)), 1e-12)
    for i in np.flatnonzero(loud):
        below = np.flatnonzero(cmnd[i, min_lag:] < YIN_THRESHOLD)
        if not len(below):
            continue
        tau = min_lag + below[0]
        while tau + 1 <= max_lag and cmnd[i, tau + 1] < cmnd[i, tau]:
            tau += 1
        f0[i] = sr / tau
    return f0


def _mel_filters(sr: int, n_fft: int, n_mels: int = 40) -> np.ndarray:
    mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    points = hz(np.linspace(mel(50.0), mel(min(8000.0, sr / 2)), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    lo, mid, hi = points[:-2, None], points[1:-1, None], points[2:, None]
    return np.maximum(0, np.minimum((bins - lo) / (mid - lo), (hi - bins) / (hi - mid)))


def log_mel(x: np.ndarray, sr: int) -> np.ndarray:
    n_fft = 1 << int(np.ceil(np.log2(0.025 * sr)))
    frames = _frames(x.astype(np.float64), n_fft, int(sr * FRAME_S)) * np.hanning(n_fft)
    power = np.abs(np.fft.rfft(frames, n_fft)) ** 2
    return np.log(power @ _mel_filters(sr, n_fft).T + 1e-8)


def _semitones(f: np.ndarray) -> np.ndarray:
    return 12 * np.log2(f / 100.0)


def _jitter(f: np.ndarray) -> float:
    st = _semitones(f[f > 0])
    return float(np.median(np.abs(np.diff(st)))) if len(st) > 2 else 0.0


def compare(candidate: np.ndarray, reference: np.ndarray, sr: int, start_s: float, end_s: float | None) -> dict:
    """Metrics on [start_s, end_s) of both signals (end None: to the shorter one's end)."""
    a, b = int(start_s / FRAME_S), None if end_s is None else int(end_s / FRAME_S)
    fc, fr = f0_track(candidate, sr), f0_track(reference, sr)
    n = min(len(fc), len(fr))
    fc, fr = fc[:n][a:b], fr[:n][a:b]
    both = (fc > 0) & (fr > 0)
    either = (fc > 0) | (fr > 0)
    mc, mr = log_mel(candidate, sr), log_mel(reference, sr)
    m = min(len(mc), len(mr))
    mc, mr = mc[:m][a:b], mr[:m][a:b]
    jitter_ref = _jitter(fr)
    return {
        "f0_rmse_st": float(np.sqrt(np.mean((_semitones(fc[both]) - _semitones(fr[both])) ** 2))) if both.any() else 0.0,
        "f0_jitter_ratio": _jitter(fc) / jitter_ref if jitter_ref > 0 else 1.0,
        "voicing_mismatch": float(np.mean(both != either)) if either.any() else 0.0,
        "logmel_dist": float(np.mean(np.abs(mc - mr))) if len(mc) else 0.0,
    }


def pair_metrics(candidate: np.ndarray, reference: np.ndarray, sr: int, patch_index: int,
                 context_patches: int = 3) -> dict:
    if candidate.ndim > 1:
        candidate = candidate.mean(axis=1)
    if reference.ndim > 1:
        reference = reference.mean(axis=1)
    start = patch_index * PATCH_SECONDS
    window = compare(candidate, reference, sr, start, start + (1 + context_patches) * PATCH_SECONDS)
    rest = compare(candidate, reference, sr, start, None)
    out = {f"window_{k}": v for k, v in window.items()}
    out.update({f"rest_{k}": v for k, v in rest.items()})
    out["duration_ratio"] = len(candidate) / len(reference)
    return out


def auc(scores: Sequence[float], failed: Sequence[bool]) -> float | None:
    """P(score of a fail > score of a pass), ties count half. None without both classes."""
    s, f = np.asarray(scores, float), np.asarray(failed, bool)
    pos, neg = s[f], s[~f]
    if not len(pos) or not len(neg):
        return None
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def score_rows(rows: Sequence[dict], audio_root: Path) -> list[dict]:
    out = []
    for row in rows:
        cand, sr = sf.read(audio_root / row["candidate_audio_path"])
        ref, sr_ref = sf.read(audio_root / row["reference_audio_path"])
        if sr != sr_ref:
            raise ValueError(f"sample rates differ for {row['candidate_audio_path']}")
        out.append({**row, **pair_metrics(cand, ref, sr, int(row["patch_index"]))})
    return out


def summarize(scored: Sequence[dict]) -> dict:
    labelled = [r for r in scored if r.get("listening_pass") in ("pass", "fail")]
    failed = [r["listening_pass"] == "fail" for r in labelled]
    names = [k for k in scored[0] if k.startswith(("window_", "rest_")) or k == "duration_ratio"] if scored else []
    by_nfe: dict[str, dict] = {}
    for nfe in sorted({int(r["nfe"]) for r in scored}):
        group = [r for r in scored if int(r["nfe"]) == nfe]
        by_nfe[str(nfe)] = {k: float(np.median([r[k] for r in group])) for k in names}
    return {
        "rows": len(scored), "labelled": len(labelled), "fails": sum(failed),
        "auc_fail_vs_pass": {k: auc([r[k] for r in labelled], failed) for k in names},
        "median_by_nfe": by_nfe,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pairs", required=True, type=Path,
                        help="CSV with candidate_audio_path, reference_audio_path, patch_index, nfe and "
                             "optionally listening_pass (pass/fail/unknown), e.g. human_review_evidence.csv")
    parser.add_argument("--audio-root", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="write per-row metrics CSV here")
    args = parser.parse_args(argv)
    with args.pairs.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    scored = score_rows(rows, args.audio_root)
    if args.out:
        with args.out.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(scored[0]))
            writer.writeheader()
            writer.writerows(scored)
    print(json.dumps(summarize(scored), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
