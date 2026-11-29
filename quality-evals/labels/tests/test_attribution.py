"""Tests for attribution.py: one hand-made case per class, plus a check against all 972 published clips."""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attribution import attribute, repeated_insertions  # noqa: E402

KETTLE = "The kettle is already on the stove."
INTRO = "Hey, Adam here. Let's create something that feels real, sounds human, and connects every time."
PUBLISHED = ROOT.parent / "wer_cer" / "results" / "nfe_benchmark" / "clips_arush.csv"
CAP = {"orig_3090": 57, "xvector_4090": 80}   # max_generate_length in patches (9.12 s and 12.8 s)


def test_exact_match_is_ok():
    a = attribute(KETTLE, "the kettle is already on the stove")
    assert a["primary"] == "ok" and a["flags"] == [] and a["word_errors"] == 0 and a["valid"]


def test_substitution_is_pronunciation():
    a = attribute(KETTLE, "the kettle is already on the stone")
    assert a["primary"] == "pronunciation" and a["flags"] == ["pronunciation"]
    assert a["events"] == [(6, 7, "substitute", "stove", "stone")]


def test_missing_end_is_truncation():
    a = attribute(KETTLE, "the kettle is already on")
    assert a["primary"] == "truncation" and a["flags"] == ["truncation"]
    assert (a["tail_missing_words"], a["tail_hyp_words"], a["dels"]) == (2, 0, 2)


def test_garbled_end_is_not_truncation():
    """Something was said where the ending should be, so this is a pronunciation error, not an early stop."""
    a = attribute(KETTLE, "the kettle is already on a stow")
    assert "truncation" not in a["flags"] and a["primary"] == "pronunciation"


def test_cut_by_cap_is_invalid_not_truncation():
    a = attribute(KETTLE, "the kettle is already on", duration_s=12.8, max_generate_length=80)
    assert a["primary"] == "invalid" and "truncated_at_cap" in a["flags"] and "truncation" not in a["flags"]
    assert a["valid"] is False


def test_one_patch_short_of_cap_is_not_at_cap():
    a = attribute(KETTLE, "the kettle is already on", duration_s=12.64, max_generate_length=80)
    assert a["at_cap"] is False and a["primary"] == "truncation"


def test_cap_reached_after_whole_sentence_is_judged():
    a = attribute(KETTLE, "the kettle is already on the stove", at_cap=True)
    assert a["primary"] == "ok" and a["flags"] == ["reached_cap"] and a["valid"]


def test_loop_into_cap_is_repetition_failure_not_invalid():
    a = attribute("I said no.", "i said no no no no no no", at_cap=True)
    assert a["primary"] == "repetition" and "truncated_at_cap" not in a["flags"]
    assert a["repeated_words"] == 5


def test_repetition_of_a_phrase():
    a = attribute(KETTLE, "the kettle is already the kettle is already on the stove")
    assert a["primary"] == "repetition" and a["repeats"] == ["the kettle is already"]
    assert "pronunciation" not in a["flags"] and a["ins"] == 4


def test_repetition_in_reference_is_not_flagged():
    a = attribute("That that is all.", "that that is all")
    assert a["primary"] == "ok"


def test_repeated_insertions_prefers_longest_unit():
    words = "a b a b c".split()
    assert repeated_insertions(words, {2, 3}) == [(2, 2, "a b")]
    assert repeated_insertions(words, {4}) == []


def test_trailing_words_after_complete_sentence_are_extra_speech():
    a = attribute("Wait, you are leaving already?", "wait you are leaving already that is")
    assert a["primary"] == "extra_speech" and a["extra_words"] == ["that", "is"]
    assert "pronunciation" not in a["flags"]


def test_mispronounced_last_word_split_in_two_is_pronunciation():
    """gnocchi -> 'new cave': the extra word belongs to the wrong last word, so it is not extra speech."""
    a = attribute("Pass the quinoa and the gnocchi.", "pass the quinoa and the new cave")
    assert a["primary"] == "pronunciation" and "extra_speech" not in a["flags"]


def test_leading_words_before_first_word_are_extra_speech():
    a = attribute(KETTLE, "so the kettle is already on the stove")
    assert a["primary"] == "extra_speech" and a["extra_words"] == ["so"]


def test_nothing_recognised_is_unintelligible():
    a = attribute(KETTLE, "mumble grumble")
    assert a["primary"] == "unintelligible" and a["valid"]


def test_rejected_audio_is_invalid():
    a = attribute(KETTLE, "", asr_status="rejected: silent (RMS 0.00000 < 0.001)")
    assert a["primary"] == "invalid" and a["flags"] == ["asr_rejected"]


def test_leaked_intro_is_invalid_and_set_aside():
    a = attribute(KETTLE, f"{INTRO} {KETTLE}")
    assert a["primary"] == "invalid" and a["flags"] == ["prompt_leak"] and a["word_errors"] == 0
    assert a["intro_words"] == 16


def test_multiple_flags_are_kept():
    a = attribute(KETTLE, "the kettle is is already on")
    assert a["flags"] == ["truncation", "repetition"] and a["primary"] == "truncation"


@pytest.mark.skipif(not PUBLISHED.is_file(), reason="published results not present")
def test_counts_match_published_scores_on_all_clips():
    """S/D/I must equal wer_scoring's no_intro counts on every published clip, and the class counts are pinned."""
    d = pd.read_csv(PUBLISHED)
    assert len(d) == 972
    primary = Counter()
    for r in d.itertuples():
        a = attribute(r.text, r.transcript if isinstance(r.transcript, str) else "", asr_status=r.asr_status,
                      duration_s=r.duration_s, max_generate_length=CAP[r.run_id])
        assert (a["subs"], a["dels"], a["ins"]) == (r.subs_no_intro, r.dels_no_intro, r.ins_no_intro), r.file
        primary[(r.run_id, a["primary"])] += 1
    assert primary[("orig_3090", "invalid")] == 486          # every orig clip has the intro or an error flag
    assert primary[("xvector_4090", "truncation")] == 3       # p015 NFE 12, 16, 32 drop "in total"
    assert primary[("xvector_4090", "repetition")] == 1       # p043 NFE 20 loops "no no no" into the cap
    # 162 xvector clips reach the 12.8 s cap: 157 are cut off (invalid), 5 finished the sentence first (judged)
    assert primary[("xvector_4090", "invalid")] == 157
