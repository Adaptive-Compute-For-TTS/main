"""PROVISIONAL pass/fail labels from the archived NFE sweeps, until Arush and Atharv's labels land.

Rule (label version `provisional-v0`): a clip passes at NFE b when, against the same prompt and seed
at the reference NFE (default: the largest in the sweep),

    wer(b) <= wer(ref) + wer_margin    and    sim_ref(b) >= sim_ref(ref) - sim_margin

This is a placeholder so the calibration pipeline can run end to end. It is not the team's quality
definition, and it makes the reference NFE pass by construction.

Input: quality-evals/speaker_sim/results/watai_exp/clips.csv (per-clip SIM, WER, from Atharv and
Arush). In that file the `category` column holds the length bucket (short / medium / long).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union

LABEL_VERSION = "provisional-v0"


@dataclass(frozen=True)
class LabelRule:
    wer_margin: float = 0.05
    sim_margin: float = 0.02
    reference_nfe: Optional[int] = None  # None = largest NFE in the data

    def describe(self) -> str:
        ref = "max NFE" if self.reference_nfe is None else f"NFE {self.reference_nfe}"
        return (f"{LABEL_VERSION}: pass if WER <= WER({ref}) + {self.wer_margin} and "
                f"SIM >= SIM({ref}) - {self.sim_margin}, same prompt and seed")


def load_clips(path: Union[str, Path], run_id: str = "xvector_4090",
               length_buckets: Iterable[str] = ("short", "medium")) -> list[dict]:
    """Rows of one run, restricted to the clean length buckets.

    Defaults follow quality-evals: `xvector_4090` short + medium is the clean subset. `orig_3090` has a
    spoken intro and a 9.12 s cap, and every long x-vector clip is cut off at 12.8 s.
    """
    buckets = set(length_buckets)
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["run_id"] == run_id and r["category"] in buckets]
    if not rows:
        raise ValueError(f"no rows for run_id={run_id!r} and buckets {sorted(buckets)} in {path}")
    bad = [r for r in rows if r.get("error")]
    if bad:
        raise ValueError(f"{len(bad)} rows have a scorer error, e.g. {bad[0]['prompt_id']} NFE {bad[0]['nfe']}")
    return rows


def make_labels(rows: list[dict], rule: LabelRule = LabelRule()) -> list[dict]:
    """One dict per clip: prompt_id, seed, nfe, label, plus the metrics the label came from."""
    by_key: dict[tuple[str, int], dict[int, dict]] = {}
    for r in rows:
        by_key.setdefault((r["prompt_id"], int(r["seed"])), {})[int(r["nfe"])] = r
    nfes = sorted({n for d in by_key.values() for n in d})
    ref_nfe = rule.reference_nfe if rule.reference_nfe is not None else nfes[-1]
    out = []
    for (prompt_id, seed), d in sorted(by_key.items()):
        if set(d) != set(nfes):
            raise ValueError(f"{prompt_id} seed {seed} is missing NFE {sorted(set(nfes) - set(d))}")
        ref = d[ref_nfe]
        w0, s0 = float(ref["wer"]), float(ref["sim_ref"])
        for nfe in nfes:
            r = d[nfe]
            w, s = float(r["wer"]), float(r["sim_ref"])
            ok = (w <= w0 + rule.wer_margin + 1e-12) and (s >= s0 - rule.sim_margin - 1e-12)
            out.append({
                "prompt_id": prompt_id, "seed": seed, "nfe": nfe, "label": int(ok),
                "length": r["category"], "wer": w, "sim_ref": s, "wer_ref_nfe": w0, "sim_ref_nfe": s0,
            })
    return out


def write_labels(path: Union[str, Path], labels: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(labels[0].keys()))
        w.writeheader()
        w.writerows(labels)
