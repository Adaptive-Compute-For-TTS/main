"""Per-clip error attribution: why a clip's transcript differs from the text it should say.

Every flag that applies is kept (a clip can be truncated and mispronounced). `primary` is one class for
display only, by precedence invalid > unintelligible > truncation > repetition > extra_speech > pronunciation > ok.

    invalid          the clip cannot be judged: ASR rejected it (silent / too short), the leaked voice-prompt
                     intro is in it (prompt_leak), or the generation length cap cut the sentence off
                     (truncated_at_cap: a config limit, not model quality; wav-validation marks it INVALID too).
                     Reaching the cap is flagged reached_cap; it is not invalid when the whole sentence was heard,
                     or when a repetition loop is what ran the clip into the cap (then it is a repetition failure)
    unintelligible   valid audio, but no reference word was recognised at all
    truncation       speech stops early: reference words after the last correctly heard word are missing and
                     nothing was said after that word, and the clip did not hit the cap
    repetition       an n-gram (n <= MAX_NGRAM) repeats back to back and one copy is an insertion
    extra_speech     inserted words before the first reference word or after the last one, when that first/last
                     word was heard correctly ("... leaving already that is"); not repetition
    pronunciation    any other substitution, deletion or insertion

`events` lists every error as (ref_start, ref_end, op, ref_text, hyp_text), so labels.py can tell whether the
same error also appears in the NFE-32 reference clip (an NFE-invariant error) or in another ASR's transcript.
"""
from __future__ import annotations

import sys
from pathlib import Path

import jiwer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wer_cer"))
sys.path.insert(0, str(HERE.parents[1] / "wav-validation" / "src"))

from metrics import normalize  # noqa: E402
from wer_scoring import split_intro  # noqa: E402
from wav_validation.checks import cap_check  # noqa: E402

PRIMARY_ORDER = ("invalid", "unintelligible", "truncation", "repetition", "extra_speech", "pronunciation", "ok")
INVALID_FLAGS = ("asr_rejected", "prompt_leak", "truncated_at_cap")
MAX_NGRAM = 4


def align(ref_words, hyp_words):
    """Alignment chunks (op, ref_start, ref_end, hyp_start, hyp_end), op in equal/substitute/delete/insert."""
    if not ref_words and not hyp_words:
        return []
    if not hyp_words:
        return [("delete", 0, len(ref_words), 0, 0)]
    if not ref_words:
        return [("insert", 0, 0, 0, len(hyp_words))]
    out = jiwer.process_words(" ".join(ref_words), " ".join(hyp_words))
    return [(c.type, c.ref_start_idx, c.ref_end_idx, c.hyp_start_idx, c.hyp_end_idx) for c in out.alignments[0]]


def repeated_insertions(hyp_words, inserted):
    """Back-to-back repeats hyp[i:i+n] == hyp[i+n:i+2n] where one whole copy is inserted words.

    Returns a list of (hyp_start, n, text) for the inserted copy; each inserted position is used at most once."""
    found, used = [], set()
    for n in range(MAX_NGRAM, 0, -1):          # longest unit first, so "a b a b" is one 2-gram, not two 1-grams
        for i in range(len(hyp_words) - 2 * n + 1):
            if hyp_words[i:i + n] != hyp_words[i + n:i + 2 * n]:
                continue
            for start in (i + n, i):           # prefer calling the second copy the extra one
                span = set(range(start, start + n))
                if span <= inserted and not span & used:
                    used |= span
                    found.append((start, n, " ".join(hyp_words[start:start + n])))
                    break
    return sorted(found)


def attribute(reference, transcript, *, asr_status="ok", duration_s=None, max_generate_length=None,
              num_patches=None, at_cap=None):
    """Attribute one clip's errors. Pass at_cap directly, or duration_s + max_generate_length (patches) and
    optionally num_patches, which go through wav-validation's cap_check (the team's one cap rule)."""
    ref_words, hyp_all = normalize(reference).split(), normalize(transcript).split()
    flags = []
    if asr_status != "ok":
        flags.append("asr_rejected")

    intro_words = 0
    if ref_words and hyp_all:
        intro_words, _ = split_intro(ref_words, hyp_all)
    if intro_words:
        flags.append("prompt_leak")
    hyp_words = hyp_all[intro_words:]

    if at_cap is None and max_generate_length is not None and duration_s is not None:
        at_cap = cap_check(duration_s, num_patches, max_generate_length)["at_cap"]

    chunks = align(ref_words, hyp_words)
    hits = [c for c in chunks if c[0] == "equal"]
    first_hit_hyp = hits[0][3] if hits else len(hyp_words)
    last_hit_ref, last_hit_hyp = (hits[-1][2], hits[-1][4]) if hits else (0, 0)
    tail_missing = len(ref_words) - last_hit_ref      # reference words after the last correctly heard word
    tail_hyp = len(hyp_words) - last_hit_hyp          # transcript words after that word

    inserted = {j for c in chunks if c[0] == "insert" for j in range(c[3], c[4])}
    repeats = repeated_insertions(hyp_words, inserted)
    repeat_pos = {j for start, n, _ in repeats for j in range(start, start + n)}
    # Extra speech only around a correctly heard first/last reference word: if the last word itself is wrong
    # ("gnocchi" -> "new cave"), the inserted words are part of that mispronunciation, not added speech.
    outside = set()
    if hits:
        if hits[0][1] == 0:
            outside |= {j for j in inserted if j < first_hit_hyp}
        if last_hit_ref == len(ref_words):
            outside |= {j for j in inserted if j >= last_hit_hyp}
    extra = sorted(outside - repeat_pos)

    subs = sum(c[2] - c[1] for c in chunks if c[0] == "substitute")
    dels = sum(c[2] - c[1] for c in chunks if c[0] == "delete")
    ins = len(inserted)
    tail_dels = sum(c[2] - c[1] for c in chunks if c[0] == "delete" and c[1] >= last_hit_ref)

    # Reaching the cap only makes a clip unjudgeable when it may have cut the sentence off. If the whole
    # sentence was heard, the cap cost nothing; if a repetition loop ran into the cap, the loop is the failure.
    if at_cap:
        flags.append("reached_cap")
        if (tail_missing >= 1 or not hits) and not repeats:
            flags.append("truncated_at_cap")
    truncated = bool(ref_words) and bool(hits) and tail_missing >= 1 and tail_hyp == 0 and not at_cap
    if ref_words and not hits and "asr_rejected" not in flags:
        flags.append("unintelligible")
    if truncated:
        flags.append("truncation")
    if repeats:
        flags.append("repetition")
    if extra:
        flags.append("extra_speech")
    # errors not explained above: substitutions, deletions inside the sentence, other insertions
    # (a rejected clip has no transcript, so there is nothing to attribute)
    other_dels = dels - (tail_dels if truncated else 0)
    other_ins = ins - len(repeat_pos) - len(extra)
    if (subs or other_dels or other_ins) and "asr_rejected" not in flags:
        flags.append("pronunciation")

    events = []
    for op, r0, r1, h0, h1 in chunks:
        if op != "equal":
            events.append((r0, r1, op, " ".join(ref_words[r0:r1]), " ".join(hyp_words[h0:h1])))

    if any(f in flags for f in INVALID_FLAGS):
        primary = "invalid"
    else:
        primary = next((p for p in PRIMARY_ORDER[1:-1] if p in flags), "ok")
    return {
        "primary": primary, "flags": flags, "valid": primary != "invalid",
        "ref_words": len(ref_words), "subs": subs, "dels": dels, "ins": ins,
        "word_errors": subs + dels + ins,
        "tail_missing_words": tail_missing if hits else len(ref_words), "tail_hyp_words": tail_hyp,
        "repeated_words": len(repeat_pos), "repeats": [text for _, _, text in repeats][:5],
        "extra_words": [hyp_words[j] for j in extra],
        "intro_words": intro_words, "at_cap": at_cap, "events": events,
        # for re-scoring "as if Whisper had heard these words" (labels.py); hyp_words exclude a leaked intro
        "ref_word_list": ref_words, "hyp_word_list": hyp_words, "chunks": chunks, "last_hit_ref": last_hit_ref,
    }


def repaired_words(attr, ref_positions):
    """The transcript words with the reference words at ref_positions restored (substituted or deleted ones).

    Used to ask: would this clip pass if Whisper had heard those words? Insertions are kept as they are."""
    ref, hyp, out = attr["ref_word_list"], attr["hyp_word_list"], []
    for op, r0, r1, h0, h1 in attr["chunks"]:
        if op in ("substitute", "delete") and all(i in ref_positions for i in range(r0, r1)):
            out.extend(ref[r0:r1])
        else:
            out.extend(hyp[h0:h1])
    return out
