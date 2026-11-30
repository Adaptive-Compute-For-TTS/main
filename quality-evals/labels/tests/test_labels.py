"""Tests for labels.py: per-clip judging, ASR combination, request targets, and the CLI end to end."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attribution import attribute  # noqa: E402
from labels import (CANDIDATE_NFES, Policy, build, combine, common_errors, judge,  # noqa: E402
                    request_target)

KETTLE = "The kettle is already on the stove."
P = Policy()


def entry(transcript, nfe=32, prompt="p001", text=KETTLE, run="r", status="ok", duration=3.0, seed=None,
          speaker=None):
    """A score_demo-style entry whose wer/cer come from the same scorer score_demo uses."""
    from wer_scoring import score_clip
    s = score_clip(text, transcript)
    e = {"run_id": run, "prompt_id": prompt, "nfe": nfe, "reference_text": text, "transcript": transcript,
         "asr_status": status, "duration_s": duration, "wer": round(s["wer_no_intro"], 4),
         "cer": round(s["cer_no_intro"], 4), "audio": f"{prompt}_{nfe}.wav", "audio_sha256": f"{prompt}{nfe}"}
    if seed is not None:
        e["seed"] = seed
    if speaker is not None:
        e["speaker_id"] = speaker
    return e


def jud(cand_t, ref_t=None, at_cap=False, ref_at_cap=False, text=KETTLE):
    """Judge a candidate against an NFE-32 reference that, by default, says the text perfectly."""
    ref_t = text if ref_t is None else ref_t
    c, r = entry(cand_t, 8, text=text), entry(ref_t, 32, text=text)
    ca = attribute(text, cand_t, at_cap=at_cap)
    ra = attribute(text, ref_t, at_cap=ref_at_cap)
    return judge(c, ca, r, ra, P)


def test_policy_defaults_are_the_teams_proposal_and_validated():
    assert (P.max_wer, P.max_cer, P.max_delta_wer, P.max_delta_cer, P.reference_nfe) == (0.10, 0.10, 0.05, 0.03, 32)
    assert P.team_approved is False and "unapproved" in P.protocol_version
    with pytest.raises(ValueError):
        Policy(max_wer=1.5)
    with pytest.raises(ValueError):
        Policy(max_cer=float("nan"))


def test_judge_pass_and_each_failure():
    assert jud(KETTLE) == (True, "pass")
    assert jud("the kettle is already on") == (False, "fails_truncation")
    assert jud("the kettle is already the kettle is already on the stove") == (False, "fails_repetition")
    assert jud("mumble grumble") == (False, "fails_unintelligible")
    assert jud("the kettle is ready on the stone") == (False, "fails_absolute")       # 2/7 words wrong


def test_judge_unknown_cases():
    assert jud("the kettle is already on", at_cap=True) == (None, "candidate_truncated_at_cap")
    assert jud(KETTLE, ref_t="the kettle is", ref_at_cap=True) == (None, "reference_invalid")
    c, ca = entry(KETTLE, 8), attribute(KETTLE, KETTLE)
    assert judge(c, ca, None, None, P) == (None, "reference_missing")
    # a definite failure does not need a reference
    t = "the kettle is already on"
    assert judge(entry(t, 8), attribute(KETTLE, t), None, None, P) == (False, "fails_truncation")


def test_judge_delta_only_failure():
    """Under the absolute bar but more than 0.05 WER worse than the NFE-32 reference."""
    # 13 plain words (number words would be merged into one number by the normalizer)
    text = "the old red barn stood alone on the quiet hill above the river"
    one_wrong = "the old red barn stood alone on the quiet hill above the rover"     # WER 1/13 = 0.077
    assert jud(one_wrong, text=text) == (False, "fails_delta_only")
    # same error in the reference: delta 0, so it passes
    same = one_wrong
    assert jud(same, ref_t=same, text=text) == (True, "pass")


def test_reference_judged_against_itself():
    r, ra = entry(KETTLE, 32), attribute(KETTLE, KETTLE)
    assert judge(r, ra, r, ra, P) == (True, "pass_reference")


def test_combine_requires_agreement():
    assert combine({"small": (True, "pass"), "large-v3": (True, "pass")}) == (True, "pass")
    assert combine({"small": (False, "fails_absolute"), "large-v3": (False, "fails_truncation")}) == \
        (False, "small:fails_absolute+large-v3:fails_truncation")
    lab, why = combine({"small": (False, "fails_truncation"), "large-v3": (True, "pass")})
    assert lab is None and why == "asr_disagreement(small=False, large-v3=True)"
    lab, why = combine({"small": (None, "candidate_truncated_at_cap"), "large-v3": (False, "fails_absolute")})
    assert lab is None and why.startswith("asr_disagreement")


def test_request_target_statuses():
    b = CANDIDATE_NFES
    t = request_target({n: n >= 8 for n in b})
    assert t["status"] == "target" and t["min_pass_nfe"] == 8 and not t["non_monotone"]
    assert t["targets"] == [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] and t["mask"] == [1] * 9

    t = request_target({**{n: n >= 8 for n in b}, 4: None})
    assert t["status"] == "target_upper_bound" and t["mask"][0] == 0 and t["targets"][0] == 0.0

    t = request_target({n: False for n in b})
    assert t["status"] == "no_acceptable_candidate" and t["all_tested_failed"] and t["min_pass_nfe"] is None

    t = request_target({**{n: False for n in b}, 32: None})
    assert t["status"] == "unknown" and not t["all_tested_failed"]

    t = request_target({4: False, 8: True, 16: False, 32: True})     # budgets not generated -> mask 0
    assert t["status"] == "target_upper_bound" and t["non_monotone"]  # 6 is unknown, so 8 is an upper bound
    assert t["mask"] == [1, 0, 1, 0, 0, 1, 0, 0, 1]


def test_unknown_is_never_a_failure_in_the_targets():
    t = request_target({n: None for n in CANDIDATE_NFES})
    assert t["mask"] == [0] * 9 and t["status"] == "unknown" and not t["all_tested_failed"]


def test_common_errors_match_reference_words_not_spellings():
    text = "Siobhan met Joaquin in Reykjavik."
    hyps = {4: "savan met joaquin in reykjavik", 6: "sivan mitwakeen in reykjavik", 32: "savan met joaquin in reykjavik"}
    out = common_errors({n: attribute(text, h) for n, h in hyps.items()})
    assert [w for w, _ in out] == ["siobhan"]
    assert set(out[0][1]) >= {"savan", "sivan mitwakeen"}
    assert common_errors({4: attribute(text, hyps[4]), 8: attribute(text, "siobhan met joaquin in reykjavik")}) == []
    assert common_errors({4: attribute(text, hyps[4]), 8: None}) == []


def scores_for(transcripts, run="r", prompt="p001", text=KETTLE, **kw):
    return {(run, prompt, kw.get("seed"), kw.get("speaker"), n): entry(t, n, prompt, text, run, **kw)
            for n, t in transcripts.items()}


def test_build_end_to_end_two_asrs():
    good = {n: KETTLE for n in CANDIDATE_NFES}
    small = {**scores_for(good), **scores_for({**good, 4: "the kettle is already on"}, prompt="p002")}
    large = {**scores_for(good), **scores_for(good, prompt="p002")}
    clips, requests, rep = build({"small": small, "large-v3": large}, {"r": 80})
    assert rep["clips"] == 18 and rep["requests"] == 2
    by = {(r["prompt_id"], r["nfe"]): r for r in clips}
    assert by[("p001", 4)]["quality_pass"] is True
    assert by[("p002", 4)]["quality_pass"] is None                       # only small hears the truncation
    assert by[("p002", 4)]["label_reason"] == "asr_disagreement(small=False, large-v3=True)"
    req = {r["prompt_id"]: r for r in requests}
    assert req["p001"]["status"] == "target" and req["p001"]["min_pass_nfe"] == 4
    assert req["p002"]["status"] == "target_upper_bound" and req["p002"]["min_pass_nfe"] == 6
    assert rep["asr_agreement"]["disagreement_rate_all_clips"] == round(1 / 18, 4)


def test_build_no_acceptable_candidate_and_invariant_reason():
    text = "Pass the quinoa and the gnocchi."
    bad = {n: "past the quinoa and the gnocchi" for n in CANDIDATE_NFES}
    s = scores_for(bad, text=text)
    _, requests, rep = build({"small": s}, {"r": 80})
    (r,) = requests
    assert r["status"] == "no_acceptable_candidate" and r["all_tested_failed"]
    assert r["no_acceptable_reason"] == "nfe_invariant_errors" and r["nfe_invariant_errors"]["small"] == ["pass -> past"]
    assert rep["request_status"] == {"no_acceptable_candidate": 1}


def test_build_keeps_seeds_and_speakers_apart():
    a = scores_for({n: KETTLE for n in CANDIDATE_NFES}, seed=1, speaker="a")
    b = scores_for({n: "the cattle is ready on the stone" for n in CANDIDATE_NFES}, seed=2, speaker="a")
    _, requests, _ = build({"small": {**a, **b}}, {"r": 80})
    st = {(r["seed"], r["speaker_id"]): r["status"] for r in requests}
    assert st == {(1, "a"): "target", (2, "a"): "no_acceptable_candidate"}


def test_build_refuses_missing_cap_mismatched_files_and_odd_budgets():
    s = scores_for({4: KETTLE, 32: KETTLE})
    with pytest.raises(ValueError, match="max_generate_length"):
        build({"small": s}, {})
    with pytest.raises(ValueError, match="different clips"):
        build({"small": s, "large-v3": scores_for({4: KETTLE})}, {"r": 80})
    with pytest.raises(ValueError, match="not a candidate budget"):
        build({"small": scores_for({5: KETTLE})}, {"r": 80})


def jud1(cand_t, text=KETTLE, misheard=frozenset(), ref_t=None):
    """Judge as with a single ASR (truncation cannot be confirmed)."""
    ref_t = text if ref_t is None else ref_t
    c, r = entry(cand_t, 8, text=text), entry(ref_t, 32, text=text)
    return judge(c, attribute(text, cand_t), r, attribute(text, ref_t), P,
                 confirm_truncation=False, misheard_words=frozenset(misheard))


def test_single_asr_truncation_is_unknown_unless_it_fails_anyway():
    """Listening check p015: Whisper dropped 'in total', the voice said it. One ASR cannot confirm an early stop."""
    text = "Revenue grew by 12.5% last quarter, rising from $1,200,000 to roughly $1,350,000 in total."
    heard = "Revenue grew by 12.5% last quarter, rising from $1.2 million to roughly $1.35 million."
    assert jud1(heard, text=text) == (None, "truncation_unconfirmed")          # would pass with the ending
    assert jud1("the kettle is", text=KETTLE) == (None, "truncation_unconfirmed")
    # garbled as well as cut: still fails even if the ending had been heard
    assert jud1("the cattle was ready on", text=KETTLE) == (False, "fails_absolute")
    # two agreeing ASRs keep it a failure (judge default)
    assert jud("the kettle is already on") == (False, "fails_truncation")


def test_short_audio_confirms_a_single_asr_truncation():
    c, r = entry("the kettle is", 8), entry(KETTLE, 32)
    ca, ra = attribute(KETTLE, "the kettle is"), attribute(KETTLE, KETTLE)
    one = dict(confirm_truncation=False)
    assert judge(c, ca, r, ra, P, **one, length_ratio=0.5) == (False, "fails_truncation_short_audio")
    assert judge(c, ca, r, ra, P, **one, length_ratio=0.8) == (None, "truncation_unconfirmed")   # natural spread
    assert judge(c, ca, r, ra, P, **one, length_ratio=None) == (None, "truncation_unconfirmed")  # no usable reference
    with pytest.raises(ValueError):
        Policy(truncation_length_ratio=1.5)


def test_build_length_rule_needs_a_complete_nfe32_and_long_prompts_get_a_note():
    cut = {**scores_for({n: KETTLE for n in CANDIDATE_NFES}), ("r", "p001", None, None, 4): entry("the kettle is", 4, duration=1.5)}
    # NFE 32 heard stopping early too: it is no length reference, so NFE 4 stays unknown
    bad_ref = {**cut, ("r", "p001", None, None, 32): entry("the kettle is already on", 32)}
    for scores, want in ((cut, (False, "fails_truncation_short_audio")), (bad_ref, (None, "truncation_unconfirmed"))):
        clips, _, _ = build({"small": scores}, {"r": 80})
        row = next(r for r in clips if r["nfe"] == 4)
        assert (row["quality_pass"], row["label_reason"]) == want and row["duration_ratio_to_nfe32"] == 0.5
    # every clip at the cap (3 patches = 0.48 s) -> the request is noted as too long
    capped = scores_for({n: "the kettle is" for n in CANDIDATE_NFES}, duration=0.48)
    # p003: NFE 4 finishes under the cap, but its NFE-32 reference is cut (p008 in the sweep) -> also too long
    p003 = {**scores_for({32: "the kettle is"}, prompt="p003", duration=0.48), **scores_for({4: "the kettle"}, prompt="p003")}
    s = {**capped, **scores_for({4: KETTLE, 32: KETTLE}, prompt="p002"), **p003}
    _, requests, rep = build({"small": s}, {"r": 3})
    notes = {r["prompt_id"]: r["note"] for r in requests}
    too_long = "prompt length too long to evaluate"
    assert notes == {"p001": too_long, "p002": None, "p003": too_long}
    assert rep["requests_too_long_to_evaluate"] == 2


def test_misheard_word_failure_is_unknown_but_other_errors_still_fail():
    """Listening check p020: the voice says 'pass', Whisper hears 'past' at every NFE."""
    text = "Pass the quinoa and the gnocchi."
    assert jud1("past the quinoa and the gnocchi", text=text) == (False, "fails_absolute")
    assert jud1("past the quinoa and the gnocchi", text=text, misheard={"pass"}) == \
        (None, "fails_only_on_misheard_words")
    # the gnocchi error is real (NFE-specific), so the clip still fails
    assert jud1("past the quinoa and the new cave", text=text, misheard={"pass"}) == (False, "fails_absolute")
    # a misheard word never turns into a pass by itself
    assert jud1("pass the quinoa and the gnocchi", text=text, misheard={"pass"}) == (True, "pass")


def test_reviews_override_labels_and_feed_misheard_words(tmp_path):
    from labels import load_reviews
    text = "Pass the quinoa and the gnocchi."
    hyps = {n: "past the quinoa and the gnocchi" for n in CANDIDATE_NFES}
    hyps[10] = "past the quinoa and the new cave"
    s = scores_for(hyps, text=text)
    rv = tmp_path / "reviews.csv"
    rv.write_text("run_id,prompt_id,seed,speaker_id,nfe,verdict,misheard_words,notes\n"
                  "r,p001,,,4,pass,Pass,says pass\nr,p001,,,10,fail,,gnocchi wrong\n")
    reviews = load_reviews(rv, s.keys())
    clips, requests, rep = build({"small": s}, {"r": 80}, reviews=reviews)
    by = {r["nfe"]: r for r in clips}
    assert (by[4]["quality_pass"], by[4]["label_reason"], by[4]["auto_quality_pass"]) == (True, "listening_pass", None)
    assert by[10]["quality_pass"] is False and by[10]["label_reason"] == "listening_fail"
    assert by[10]["auto_label_reason"] == "fails_absolute"                     # automatic label agreed
    assert by[6]["quality_pass"] is None and by[6]["label_reason"] == "fails_only_on_misheard_words"
    (req,) = requests
    assert req["status"] == "target" and req["min_pass_nfe"] == 4
    assert rep["listening_reviews"] == {"reviewed": 2, "label_changed": ["p001 nfe4: None -> True"],
                                        "auto_label_confirmed": 1}
    bad = tmp_path / "bad.csv"
    bad.write_text("run_id,prompt_id,seed,speaker_id,nfe,verdict,misheard_words,notes\nr,p001,,,4,maybe,,\n")
    with pytest.raises(ValueError, match="not pass / fail / unsure"):
        load_reviews(bad, s.keys())
    with pytest.raises(ValueError, match="not in the scores"):
        build({"small": s}, {"r": 80}, reviews={("r", "p999", None, None, 4): {"verdict": True}})


def test_listening_sheet_hides_transcripts_until_the_key(tmp_path):
    from labels import listening_sheet
    s = scores_for({n: KETTLE for n in CANDIDATE_NFES})
    clips, _, _ = build({"small": s}, {"r": 80})
    sheet, key = listening_sheet(clips, [("r", "p001", None, None, 8, "does it say stove?")], "/audio", tmp_path)
    text = (tmp_path / "listening_sheet.csv").read_text()
    assert "/audio/p001_8.wav" in text and "/audio/p001_32.wav" in text and "does it say stove?" in text
    assert "small" not in text and "automatic" not in text            # nothing that could prime the listener
    assert key[0]["small_heard"] == KETTLE and key[0]["automatic_label"] is True
    with pytest.raises(KeyError):
        listening_sheet(clips, [("r", "p999", None, None, 8, "x")], "/audio", tmp_path)


def test_cli_writes_three_outputs(tmp_path):
    clips = {f"r__p001__nfe{n}": entry(KETTLE, n) for n in CANDIDATE_NFES}
    src = tmp_path / "wer_cer_small.json"
    src.write_text(json.dumps({"asr": {"model": "small"}, "clips": clips}))
    sim = tmp_path / "sim.csv"
    sim.write_text("run_id,prompt_id,nfe,seed,sim_ref\n" + "".join(f"r,p001,{n},42,0.9\n" for n in CANDIDATE_NFES))
    out = tmp_path / "out"
    cmd = [sys.executable, str(ROOT / "labels.py"), "--scores", f"small={src}", "--max-generate-length", "r=80",
           "--speaker-sim", str(sim), "--out-dir", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert {p.name for p in out.iterdir()} == {"clip_labels.csv", "request_targets.jsonl", "label_report.json"}
    req = json.loads((out / "request_targets.jsonl").read_text())
    assert req["status"] == "target" and req["min_pass_nfe"] == 4
    assert "0.9" in (out / "clip_labels.csv").read_text()
    bad = subprocess.run(cmd[:3] + [f"large-v3={src}"] + cmd[4:], capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode != 0 and "made with Whisper small" in bad.stderr
