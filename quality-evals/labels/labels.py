"""Request-level intelligibility labels and training targets for the adaptive-NFE predictor.

Input: score_demo.py outputs (one JSON per Whisper model, same clips), the generation cap of each run, and
optionally Atharv's speaker-similarity CSV. Output, in --out-dir:

    clip_labels.csv        one row per clip (request x NFE): per-ASR WER/CER, attribution, label and reason,
                           combined quality_pass (true/false/empty = unknown) and the patch-schema style fields
    request_targets.jsonl  one row per request (run, prompt, seed, speaker): per-budget targets + mask in the
                           predictor's format (training.targets.PatchTarget), status and min_pass_nfe
    label_report.json      counts, per-NFE pass rates, ASR agreement, censoring and data-quality rates

    python labels.py --scores small=wer_cer_small.json --scores large-v3=wer_cer_large-v3.json \\
        --max-generate-length xvector_4090=80 --speaker-sim clips.csv --out-dir labels_out

Every label is provisional: the thresholds are the predictor team's proposal (team_approved false), and final
labels need the paired listening review. A label is one of
    True   passes every criterion under every ASR
    False  a definite failure under every ASR (attributed failure, absolute bar, or worse than NFE 32)
    None   unknown: invalid clip, unusable reference, or the ASRs disagree
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from attribution import INVALID_FLAGS, attribute, repaired_words
from metrics import normalize
from wer_scoring import score_version

CANDIDATE_NFES = (4, 6, 8, 10, 12, 16, 20, 24, 32)   # = nfe-predictor-training training/contracts.py
REFERENCE_NFE = 32
FAIL_FLAGS = ("unintelligible", "truncation", "repetition")   # failures that need no reference
ID_FIELDS = ("run_id", "prompt_id", "seed", "speaker_id")
TOO_LONG_NOTE = "prompt length too long to evaluate"


@dataclass(frozen=True)
class Policy:
    """The predictor team's proposed thresholds (quality_protocol.proposed.json), not team-approved."""
    max_wer: float = 0.10
    max_cer: float = 0.10
    max_delta_wer: float = 0.05
    max_delta_cer: float = 0.03
    reference_nfe: int = REFERENCE_NFE
    # An early stop heard by one ASR counts as a failure when the clip is shorter than this fraction of the
    # NFE-32 clip. Complete passing clips of the xvector sweep go down to 0.765, so 0.75 is below natural variation.
    truncation_length_ratio: float = 0.75
    protocol_version: str = "request-intelligibility-unapproved-v1"
    team_approved: bool = False

    def __post_init__(self):
        for name in ("max_wer", "max_cer", "max_delta_wer", "max_delta_cer", "truncation_length_ratio"):
            v = getattr(self, name)
            if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1:
                raise ValueError(f"{name} must be a number between 0 and 1, got {v!r}")


def group_key(entry):
    """Request identity: a missing seed/speaker_id and None are the same value."""
    return tuple(entry.get(k) for k in ID_FIELDS)


def load_scores(path):
    """score_demo.py output -> (asr model name, {(run_id, prompt_id, seed, speaker_id, nfe): entry})."""
    data = json.loads(Path(path).read_text())
    clips = {}
    for key, e in data["clips"].items():
        k = group_key(e) + (int(e["nfe"]),)
        if k in clips:
            raise ValueError(f"{path}: two clips for {k} ({key})")
        clips[k] = e
    return data["asr"]["model"], clips


def attribute_entry(entry, max_generate_length):
    return attribute(entry["reference_text"], entry["transcript"], asr_status=entry["asr_status"],
                     duration_s=entry["duration_s"], max_generate_length=max_generate_length)


def thresholds(wer, cer, ref, ref_attr, policy, is_reference):
    """Absolute bar, then the comparison with the NFE-32 reference clip."""
    if wer > policy.max_wer or cer > policy.max_cer:
        return False, "fails_absolute"
    if ref is None:
        return None, "reference_missing"
    if not ref_attr["valid"]:
        return None, "reference_invalid"
    if wer - ref["wer"] > policy.max_delta_wer + 1e-9 or cer - ref["cer"] > policy.max_delta_cer + 1e-9:
        return False, "fails_delta_only"      # passes the absolute bar but is worse than the reference
    return True, "pass_reference" if is_reference else "pass"


def judge(cand, cand_attr, ref, ref_attr, policy, *, confirm_truncation=True, misheard_words=frozenset(),
          length_ratio=None):
    """One ASR's label for one candidate clip, given the reference (NFE-32) clip of the same request.

    confirm_truncation: False when only one ASR heard the clip. Whisper drops quiet final words (listening
        check: p015), so an early stop seen by one ASR is not a failure on its own: the clip is re-scored as if
        the missing ending had been heard, and is unknown (truncation_unconfirmed) unless it still fails.
    misheard_words: reference words a listener confirmed the voice says correctly in this request, though
        Whisper hears them wrong (p020 "pass"). A clip that fails only because of them is unknown.
    length_ratio: clip duration / NFE-32 clip duration, or None when the NFE-32 clip is not a usable length
        reference. Below policy.truncation_length_ratio the audio itself confirms a one-ASR early stop."""
    if not cand_attr["valid"]:
        flag = next(f for f in cand_attr["flags"] if f in INVALID_FLAGS)
        return None, f"candidate_{flag}"
    attributed = [f for f in FAIL_FLAGS if f in cand_attr["flags"]]
    unconfirmed = "truncation" in attributed and not confirm_truncation
    if unconfirmed and length_ratio is not None and length_ratio < policy.truncation_length_ratio:
        attributed[attributed.index("truncation")] = "truncation_short_audio"
        unconfirmed = False
    if unconfirmed:
        attributed.remove("truncation")
    if attributed:
        return False, "fails_" + "+".join(attributed)
    label, reason = thresholds(cand["wer"], cand["cer"], ref, ref_attr, policy, cand is ref)

    ref_words = cand_attr["ref_word_list"]
    excused = {i for i, w in enumerate(ref_words) if w in misheard_words}
    if unconfirmed:
        excused |= set(range(cand_attr["last_hit_ref"], len(ref_words)))
    wrong = {i for r0, r1, op, _, _ in cand_attr["events"] if op in ("substitute", "delete") for i in range(r0, r1)}
    if label is not False or not (excused & wrong):
        return (None, "truncation_unconfirmed") if unconfirmed else (label, reason)
    s = score_version(ref_words, repaired_words(cand_attr, excused))
    if thresholds(s["wer"], s["cer"], ref, ref_attr, policy, cand is ref)[0] is False:
        return label, reason                  # fails even if Whisper had heard those words
    return None, "truncation_unconfirmed" if unconfirmed else "fails_only_on_misheard_words"


def combine(per_asr):
    """per_asr: {model: (label, reason)}. The ASRs must agree; otherwise the label is unknown."""
    labels = {m: lab for m, (lab, _) in per_asr.items()}
    if len(set(labels.values())) == 1:
        label = next(iter(labels.values()))
        reasons = [r for _, r in per_asr.values()]
        if len(set(reasons)) == 1:
            return label, reasons[0]
        return label, "+".join(f"{m}:{r}" for m, (_, r) in per_asr.items())
    return None, "asr_disagreement(" + ", ".join(f"{m}={labels[m]}" for m in per_asr) + ")"


def shared_events(cand_attr, ref_attr):
    """Number of the candidate's error events that also occur, identically, in the reference clip."""
    if ref_attr is None:
        return None
    ref_events = set(ref_attr["events"])
    return sum(1 for e in cand_attr["events"] if e in ref_events)


def request_target(budget_labels, budgets=CANDIDATE_NFES):
    """Per-budget targets + mask (the training contract) and a summary status for one request.

    budget_labels: {nfe: True/False/None}; a budget that was not generated is simply absent (mask 0)."""
    mask = [int(budget_labels.get(b) is not None) for b in budgets]
    targets = [float(budget_labels.get(b) is True) for b in budgets]
    passing = [b for b in budgets if budget_labels.get(b) is True]
    if passing:
        min_pass = passing[0]
        below_known = all(budget_labels.get(b) is not None for b in budgets if b < min_pass)
        status = "target" if below_known else "target_upper_bound"
    else:
        min_pass = None
        status = "no_acceptable_candidate" if all(mask) else "unknown"
    known = [budget_labels[b] for b in budgets if budget_labels.get(b) is not None]
    non_monotone = any(lo is True and hi is False for i, lo in enumerate(known) for hi in known[i + 1:])
    return {"budgets": list(budgets), "targets": targets, "mask": mask,
            "all_tested_failed": bool(all(mask) and not any(targets)),
            "status": status, "min_pass_nfe": min_pass, "non_monotone": non_monotone}


def common_errors(attrs_by_budget):
    """Reference words that are wrong at every budget of a request (under one ASR): NFE-invariant errors.

    Matched per reference word (substituted or deleted), since Whisper may spell the same wrong word
    differently ("siobhan" -> "savan" / "sivan") or merge it with a neighbour into one alignment chunk.
    Inserted words have no reference position and are not counted. Returns [(ref_word, [heard as ...])]."""
    if not attrs_by_budget or any(a is None or not a["valid"] for a in attrs_by_budget.values()):
        return []
    wrong = []      # per budget: {reference word index: (reference word, what the chunk was heard as)}
    for a in attrs_by_budget.values():
        positions = {}
        for r0, r1, op, ref_text, hyp_text in a["events"]:
            if op in ("substitute", "delete"):
                for i, word in zip(range(r0, r1), ref_text.split()):
                    positions[i] = (word, hyp_text)
        wrong.append(positions)
    common = set.intersection(*(set(p) for p in wrong))
    return [(wrong[0][i][0], sorted({p[i][1] for p in wrong})) for i in sorted(common)]


def build(scores, max_generate_length, policy=Policy(), speaker_sim=None, budgets=CANDIDATE_NFES, reviews=None):
    """scores: {asr model: {(run, prompt, seed, speaker, nfe): entry}} for the same clips.
    max_generate_length: {run_id: patches}. speaker_sim: {(run, prompt, seed, speaker, nfe): sim_ref}.
    reviews: {clip key: {"verdict": True/False/None, "misheard_words": set, "notes": str}} from listening."""
    models = list(scores)
    reviews = reviews or {}
    keyset = set(next(iter(scores.values())))
    for m, s in scores.items():
        if set(s) != keyset:
            raise ValueError(f"score files cover different clips ({m} differs in {len(keyset ^ set(s))} clips)")
    for m, s in scores.items():
        for k, e in s.items():
            if e["reference_text"] != scores[models[0]][k]["reference_text"]:
                raise ValueError(f"clip {k}: {m} has a different reference text")
    keys = sorted(keyset, key=lambda k: tuple("" if v is None else str(v) for v in k[:4]) + (k[4],))
    for k in keys:
        if k[4] not in budgets:
            raise ValueError(f"clip {k}: NFE {k[4]} is not a candidate budget {budgets}")
    runs = {k[0] for k in keys}
    if runs - set(max_generate_length):
        raise ValueError(f"no max_generate_length for runs {sorted(runs - set(max_generate_length))}; "
                         "without it a clip cut by the cap would look like an early stop")

    unknown_reviews = set(reviews) - keyset
    if unknown_reviews:
        raise ValueError(f"listening reviews for clips that are not in the scores: {sorted(unknown_reviews)}")
    misheard = {}                             # request -> words a listener confirmed Whisper mishears
    for rk_, rv in reviews.items():
        misheard.setdefault(rk_[:4], set()).update(rv.get("misheard_words", ()))

    attrs = {m: {k: attribute_entry(scores[m][k], max_generate_length[k[0]]) for k in keys} for m in models}
    clip_rows, by_group = [], {}
    for k in keys:
        gk, nfe = k[:4], k[4]
        rk = gk + (policy.reference_nfe,)
        per_asr, row = {}, {"run_id": k[0], "prompt_id": k[1], "seed": k[2], "speaker_id": k[3], "nfe": nfe}
        base, ref_entry = scores[models[0]][k], scores[models[0]].get(rk)
        length_ratio = (round(base["duration_s"] / ref_entry["duration_s"], 4)
                        if ref_entry and ref_entry["duration_s"] else None)
        # the NFE-32 clip is a length reference only if it is valid and no ASR hears it stop early
        ref_complete = ref_entry is not None and all(attrs[m][rk]["valid"] and "truncation" not in attrs[m][rk]["flags"]
                                                     for m in models)
        for m in models:
            cand, ca = scores[m][k], attrs[m][k]
            ref, ra = scores[m].get(rk), attrs[m].get(rk)
            per_asr[m] = judge(cand, ca, ref, ra, policy, confirm_truncation=len(models) > 1,
                               misheard_words=frozenset(misheard.get(gk, ())),
                               length_ratio=length_ratio if ref_complete else None)
            row.update({f"{m}_wer": cand["wer"], f"{m}_cer": cand["cer"], f"{m}_transcript": cand["transcript"],
                        f"{m}_primary": ca["primary"], f"{m}_flags": "|".join(ca["flags"]),
                        f"{m}_delta_wer": None if ref is None else round(cand["wer"] - ref["wer"], 4),
                        f"{m}_delta_cer": None if ref is None else round(cand["cer"] - ref["cer"], 4),
                        f"{m}_error_events": len(ca["events"]),
                        f"{m}_errors_shared_with_reference": shared_events(ca, ra),
                        f"{m}_label": per_asr[m][0], f"{m}_reason": per_asr[m][1]})
        auto_label, auto_reason = combine(per_asr)
        label, reason = auto_label, auto_reason
        review = reviews.get(k, {})
        if review.get("verdict") is not None:  # a listening verdict is the final word for that clip
            label, reason = review["verdict"], "listening_pass" if review["verdict"] else "listening_fail"
        flags_any = {f for m in models for f in attrs[m][k]["flags"]}
        row.update({
            "quality_pass": label, "label_reason": reason, "label_protocol": policy.protocol_version,
            "auto_quality_pass": auto_label, "auto_label_reason": auto_reason,
            "listening_verdict": {True: "pass", False: "fail"}.get(review.get("verdict"), "unsure" if review else None),
            "listening_notes": review.get("notes") or None,
            "reference_text": base["reference_text"], "duration_s": base["duration_s"],
            "duration_ratio_to_nfe32": length_ratio,   # confirms one-ASR early stops (Policy.truncation_length_ratio)
            "audio": base["audio"], "audio_sha256": base["audio_sha256"], "at_cap": attrs[models[0]][k]["at_cap"],
            # patch-schema style fields (training.contracts)
            "audio_valid": all(attrs[m][k]["valid"] for m in models),
            "not_truncated": not ({"truncation", "truncated_at_cap"} & flags_any),
            "sim_ref": None if speaker_sim is None else speaker_sim.get(k),
        })
        clip_rows.append(row)
        by_group.setdefault(gk, {})[nfe] = row

    request_rows = []
    for gk, rows in by_group.items():
        t = request_target({b: r["quality_pass"] for b, r in rows.items()}, budgets)
        invariant = {m: common_errors({b: attrs[m].get(gk + (b,)) for b in budgets}) for m in models}
        nac = t["status"] == "no_acceptable_candidate"
        CAP = "candidate_truncated_at_cap"
        ref_cut = rows.get(policy.reference_nfe, {}).get("label_reason") == CAP
        request_rows.append({
            "run_id": gk[0], "prompt_id": gk[1], "seed": gk[2], "speaker_id": gk[3],
            "text": next(iter(rows.values()))["reference_text"], **t,
            "reasons": {str(b): rows[b]["label_reason"] if b in rows else "not_generated" for b in budgets},
            "nfe_invariant_errors": {m: [f"{ref or '(inserted)'} -> {' / '.join(v or '(deleted)' for v in hyps)}"
                                         for ref, hyps in invariant[m]] for m in models},
            "no_acceptable_reason": (None if not nac else
                                     "nfe_invariant_errors" if all(invariant[m] for m in models) else
                                     "budget_failures"),
            "label_protocol": policy.protocol_version, "asr_models": models,
            # every clip cut by the generation cap, or unknown because its NFE-32 reference was:
            # needs regeneration with a higher max_generate_length
            "note": TOO_LONG_NOTE if all(r["label_reason"] == CAP or (r["label_reason"] == "reference_invalid"
                                                                      and ref_cut) for r in rows.values()) else None,
        })
    return clip_rows, request_rows, report(clip_rows, request_rows, models, policy, budgets)


def _count(rows, key):
    out = {}
    for r in rows:
        v = r[key]
        v = str(v).lower() if v is None or isinstance(v, bool) else str(v)
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def report(clip_rows, request_rows, models, policy, budgets):
    per_nfe = {}
    for b in budgets:
        rows = [r for r in clip_rows if r["nfe"] == b]
        known = [r for r in rows if r["quality_pass"] is not None]
        passed = sum(r["quality_pass"] is True for r in rows)
        per_nfe[str(b)] = {"clips": len(rows), "known": len(known), "unknown": len(rows) - len(known), "pass": passed,
                           "fail": sum(r["quality_pass"] is False for r in rows),
                           "pass_rate_of_known": round(passed / len(known), 4) if known else None}
    agreement = None
    if len(models) > 1:
        both = [r for r in clip_rows if all(r[f"{m}_label"] is not None for m in models)]
        agreement = {"clips_known_under_every_asr": len(both),
                     "agree": sum(len({r[f"{m}_label"] for m in models}) == 1 for r in both),
                     "disagreement_rate_all_clips": round(sum(r["label_reason"].startswith("asr_disagreement")
                                                              for r in clip_rows) / len(clip_rows), 4)}
    targets = [r for r in request_rows if r["status"] in ("target", "target_upper_bound")]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "policy": asdict(policy), "asr_models": models, "budgets": list(budgets),
        "clips": len(clip_rows), "requests": len(request_rows),
        "clip_labels": _count(clip_rows, "quality_pass"), "clip_reasons": _count(clip_rows, "label_reason"),
        "per_nfe": per_nfe, "asr_agreement": agreement,
        "listening_reviews": {
            "reviewed": sum(r["listening_verdict"] is not None for r in clip_rows),
            "label_changed": [f"{r['prompt_id']} nfe{r['nfe']}: {r['auto_quality_pass']} -> {r['quality_pass']}"
                              for r in clip_rows if r["listening_verdict"] in ("pass", "fail")
                              and r["auto_quality_pass"] != r["quality_pass"]],
            "auto_label_confirmed": sum(r["listening_verdict"] in ("pass", "fail")
                                        and r["auto_quality_pass"] == r["quality_pass"] for r in clip_rows)},
        "request_status": _count(request_rows, "status"),
        "no_acceptable_reason": _count([r for r in request_rows if r["no_acceptable_reason"]], "no_acceptable_reason"),
        "min_pass_nfe": _count(targets, "min_pass_nfe"),
        "non_monotone_rate_of_targets": round(sum(r["non_monotone"] for r in targets) / len(targets), 4)
        if targets else None,
        "lowest_budget_passes_rate_of_targets":
            round(sum(r["min_pass_nfe"] == budgets[0] for r in targets) / len(targets), 4) if targets else None,
        "requests_with_no_known_label": sum(not any(r["mask"]) for r in request_rows),
        "requests_too_long_to_evaluate": sum(r["note"] == TOO_LONG_NOTE for r in request_rows),
    }


def load_speaker_sim(path, keys):
    """Atharv's clips.csv (run_id, prompt_id, nfe, sim_ref [, seed, speaker_id]) -> {clip key: sim_ref}.
    Seed/speaker are matched only when the score files carry them too."""
    use_seed = any(k[2] is not None for k in keys)
    use_spk = any(k[3] is not None for k in keys)
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            k = (r["run_id"], r["prompt_id"], int(r["seed"]) if use_seed else None,
                 r["speaker_id"] if use_spk else None, int(r["nfe"]))
            if k in out:
                raise ValueError(f"{path}: two speaker-sim rows for {k}")
            out[k] = float(r["sim_ref"]) if r.get("sim_ref") not in (None, "") else None
    return out


def load_reviews(path, keys):
    """Listening verdicts: CSV run_id, prompt_id, seed, speaker_id, nfe, verdict (pass / fail / unsure),
    misheard_words (reference words the voice says correctly but Whisper gets wrong, space separated), notes.
    Seed / speaker_id are matched only when the score files carry them, as for the speaker-sim file."""
    use_seed = any(k[2] is not None for k in keys)
    use_spk = any(k[3] is not None for k in keys)
    verdicts = {"pass": True, "fail": False, "unsure": None, "": None}
    out = {}
    with open(path, newline="") as fh:
        for i, r in enumerate(csv.DictReader(fh), 2):
            v = (r.get("verdict") or "").strip().lower()
            if v not in verdicts:
                raise ValueError(f"{path} line {i}: verdict {v!r} is not pass / fail / unsure")
            k = (r["run_id"], r["prompt_id"], int(r["seed"]) if use_seed else None,
                 r["speaker_id"] if use_spk else None, int(r["nfe"]))
            if k in out:
                raise ValueError(f"{path} line {i}: a second review for {k}")
            out[k] = {"verdict": verdicts[v], "notes": (r.get("notes") or "").strip(),
                      "misheard_words": set(normalize(r.get("misheard_words") or "").split())}
    return out


def write_outputs(out_dir, clip_rows, request_rows, rep):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "clip_labels.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(clip_rows[0]))
        w.writeheader()
        for r in clip_rows:
            w.writerow({k: "" if v is None else v for k, v in r.items()})
    with open(out_dir / "request_targets.jsonl", "w") as fh:
        for r in request_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "label_report.json").write_text(json.dumps(rep, indent=2) + "\n")


def listening_sheet(clip_rows, picks, audio_root, out_dir):
    """Paired listening sheet for hand-picked clips, in two files so the transcript cannot prime the listener.

    picks: [(run_id, prompt_id, seed, speaker_id, nfe, what_to_listen_for)]. Writes listening_sheet.csv
    (audio paths, the sentence, the question, empty verdict columns) and listening_key.csv (what each Whisper
    model heard and the automatic label: open it only after filling in the sheet)."""
    by = {(r["run_id"], r["prompt_id"], r["seed"], r["speaker_id"], r["nfe"]): r for r in clip_rows}
    models = [c[:-len("_transcript")] for c in clip_rows[0] if c.endswith("_transcript")]
    sheet, key = [], []
    for n, (run, prompt, seed, spk, nfe, focus) in enumerate(picks, 1):
        cand = by[(run, prompt, seed, spk, nfe)]
        ref = by.get((run, prompt, seed, spk, REFERENCE_NFE))
        if ref is None:
            raise ValueError(f"no NFE-{REFERENCE_NFE} reference for {(run, prompt, seed, spk)}")
        sheet.append({
            "clip": n, "prompt_id": prompt, "nfe": nfe, "sentence_it_should_say": cand["reference_text"],
            "listen_for": focus,
            "candidate_audio": str(Path(audio_root) / Path(cand["audio"]).name),
            "reference_audio_nfe32": str(Path(audio_root) / Path(ref["audio"]).name),
            "your_verdict (pass / fail / unsure)": "", "what_you_heard": "", "notes": ""})
        key.append({"clip": n, "prompt_id": prompt, "nfe": nfe,
                    **{f"{m}_heard": cand[f"{m}_transcript"] for m in models},
                    **{f"{m}_heard_nfe32": ref[f"{m}_transcript"] for m in models},
                    "automatic_label": cand["quality_pass"], "automatic_reason": cand["label_reason"]})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("listening_sheet.csv", sheet), ("listening_key.csv", key)):
        with open(out_dir / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: "" if v is None else v for k, v in r.items()})
    return sheet, key


def parse_pairs(values, cast=str):
    out = {}
    for v in values:
        name, sep, val = v.partition("=")
        if not sep or not name or not val:
            raise SystemExit(f"error: expected NAME=VALUE, got {v!r}")
        if name in out:
            raise SystemExit(f"error: {name} given twice")
        out[name] = cast(val)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", action="append", required=True,
                    help="MODEL=score_demo.json (repeat for each Whisper model; all must cover the same clips)")
    ap.add_argument("--max-generate-length", action="append", required=True,
                    help="RUN_ID=patches the run was allowed to generate (e.g. xvector_4090=80); one per run")
    ap.add_argument("--speaker-sim", help="optional Atharv clips.csv with sim_ref (carried, no threshold)")
    ap.add_argument("--reviews", help="optional listening verdicts CSV (see load_reviews); they override labels")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    scores = {}
    for name, path in parse_pairs(a.scores).items():
        model, clips = load_scores(path)
        if model != name:
            raise SystemExit(f"error: {path} was made with Whisper {model}, not {name}")
        scores[name] = clips
    keys = next(iter(scores.values())).keys()
    sim = load_speaker_sim(a.speaker_sim, keys) if a.speaker_sim else None
    reviews = load_reviews(a.reviews, keys) if a.reviews else None
    clip_rows, request_rows, rep = build(scores, parse_pairs(a.max_generate_length, int), speaker_sim=sim,
                                         reviews=reviews)
    write_outputs(a.out_dir, clip_rows, request_rows, rep)
    print(json.dumps({k: rep[k] for k in ("clips", "requests", "clip_labels", "request_status",
                                          "no_acceptable_reason", "asr_agreement")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
