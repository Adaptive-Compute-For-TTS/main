"""Tests for score_demo.py. No Whisper: transcripts come from a pre-filled cache."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asr import ASR_SETTINGS  # noqa: E402
from wer_scoring import score_clip  # noqa: E402
from score_demo import clip_key, corpus, parse_seed, parse_speaker, score_entry, sha256  # noqa: E402

KETTLE = "The kettle is already on the stove."
INTRO = "Hey, Adam here. Let's create something that feels real, sounds human, and connects every time."


def item(text=KETTLE, run_id="r1", prompt_id="p001", nfe=20):
    return {"run_id": run_id, "prompt_id": prompt_id, "nfe": nfe, "text": text, "audio": "a.wav"}


def asr(transcript, status="ok"):
    return {"audio_sha256": "x", "transcript": transcript, "asr_status": status, "duration_s": 3.0}


def test_key_includes_nfe():
    assert clip_key("xvector_4090", "p001", 4) == "xvector_4090__p001__nfe4"
    assert clip_key("r", "p001", "20") != clip_key("r", "p001", "32")


def test_key_adds_seed_and_speaker_only_when_given():
    assert clip_key("r", "p001", 4, None, None) == "r__p001__nfe4"
    assert clip_key("r", "p001", 4, 0) == "r__p001__nfe4__seed0"            # seed 0 is a real seed
    assert clip_key("r", "p001", 4, 42, "spk-a") == "r__p001__nfe4__seed42__spkspk-a"
    assert clip_key("r", "p001", 4, speaker_id="a") == "r__p001__nfe4__spka"
    assert len({clip_key("r", "p", 4, s, v) for s in (None, 0, 1) for v in (None, "a", "b")}) == 9


def test_parse_seed_and_speaker():
    assert [parse_seed(x) for x in (None, float("nan"), "", " ", 0, "0", "042", 7.0, " 13 ")] == \
        [None, None, None, None, 0, 0, 42, 7, 13]
    for bad in (True, 1.5, "abc", "4.2"):
        with pytest.raises(ValueError):
            parse_seed(bad)
    assert [parse_speaker(x) for x in (None, float("nan"), "", "  ", "spk_1", "a.b-c")] == \
        [None, None, None, None, "spk_1", "a.b-c"]
    for bad in ("a__b", "a b", "a/b", "_a", "-x"):
        with pytest.raises(ValueError):
            parse_speaker(bad)


def test_entry_carries_seed_and_speaker_only_when_given():
    assert "seed" not in score_entry(item(), asr(KETTLE)) and "speaker_id" not in score_entry(item(), asr(KETTLE))
    e = score_entry({**item(), "seed": 0, "speaker_id": "s1"}, asr(KETTLE))
    assert (e["seed"], e["speaker_id"]) == (0, "s1")


def test_entry_matches_score_clip_no_intro():
    hyp = "the kettle is already on the stone"
    e = score_entry(item(), asr(hyp))
    s = score_clip(KETTLE, hyp)
    assert e["wer"] == pytest.approx(s["wer_no_intro"], abs=1e-4) == pytest.approx(1 / 7, abs=1e-4)
    assert e["cer"] == pytest.approx(s["cer_no_intro"], abs=1e-4)
    assert (e["word_errors"], e["ref_words"], e["subs"]) == (1, 7, 1)
    assert e["valid"] and e["flags"] == []


def test_rejected_clip_kept_as_one_and_invalid():
    e = score_entry(item(), asr("", "rejected: silent (RMS 0.00000 < 0.001)"))
    assert e["wer"] == e["cer"] == 1.0
    assert e["word_errors"] == e["ref_words"] == 7
    assert e["valid"] is False and e["flags"][0].startswith("rejected")


def test_intro_is_set_aside_and_flagged():
    e = score_entry(item(), asr(f"{INTRO} {KETTLE}"))
    assert e["wer"] == 0.0
    assert "intro_detected" in e["flags"]


def test_wer_is_uncapped():
    e = score_entry(item("Hello."), asr("hello there my good friend"))
    assert e["wer"] == 4.0


def test_corpus_is_total_over_total_not_mean():
    a = score_entry(item("Hello there.", prompt_id="p1"), asr("hello"))      # 1 error / 2 words
    b = score_entry(item(" ".join(["word"] * 48) + ".", prompt_id="p2"), asr(" ".join(["word"] * 48)))
    c = corpus([a, b])
    assert c["wer"] == pytest.approx(1 / 50, abs=1e-4)                      # mean would be 0.25
    assert (c["clips"], c["valid_clips"], c["word_errors"], c["ref_words"]) == (2, 2, 1, 50)


def run_cli(*args):
    return subprocess.run([sys.executable, str(ROOT / "score_demo.py"), *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)


@pytest.fixture
def wav_with_cache(tmp_path):
    """A synthetic WAV plus a cached transcript for it, so the CLI never loads Whisper."""
    wav = tmp_path / "clip.wav"
    sf.write(wav, 0.1 * np.sin(np.linspace(0, 2000, 48000)), 48000)
    out = tmp_path / "out" / "wer.json"
    out.parent.mkdir()
    cache = {"audio_sha256": sha256(wav), "transcript": "the kettle is already on the stone",
             "asr_status": "ok", "duration_s": 1.0, "asr": dict(ASR_SETTINGS)}
    (out.parent / f"transcripts_{ASR_SETTINGS['model']}.jsonl").write_text(json.dumps(cache) + "\n")
    return wav, out


def test_cli_single_wav_then_merge(wav_with_cache):
    wav, out = wav_with_cache
    r = run_cli("--wav", wav, "--text", KETTLE, "--run-id", "r1", "--prompt-id", "p001", "--nfe", 20, "--out", out)
    assert r.returncode == 0, r.stderr
    assert "cached" in r.stdout
    r = run_cli("--wav", wav, "--text", KETTLE, "--run-id", "r1", "--prompt-id", "p001", "--nfe", 32, "--out", out)
    assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text())
    assert list(d["clips"]) == ["r1__p001__nfe20", "r1__p001__nfe32"]
    assert d["corpus"]["word_errors"] == 2 and d["corpus"]["ref_words"] == 14
    assert set(d["by_nfe"]) == {"20", "32"}
    assert d["asr"] == ASR_SETTINGS


def test_cli_rerun_replaces_same_key(wav_with_cache):
    wav, out = wav_with_cache
    for _ in range(2):
        r = run_cli("--wav", wav, "--text", KETTLE, "--run-id", "r1", "--prompt-id", "p001", "--nfe", 4, "--out", out)
        assert r.returncode == 0, r.stderr
    assert len(json.loads(out.read_text())["clips"]) == 1


def test_cli_manifest(wav_with_cache, tmp_path):
    wav, out = wav_with_cache
    m = tmp_path / "manifest.csv"
    m.write_text(f"audio_path,text,prompt_id,nfe\n{wav.name},{KETTLE},p001,4\n{wav.name},{KETTLE},p001,20\n")
    r = run_cli("--manifest", m, "--run-id", "xvector_4090", "--out", out)
    assert r.returncode == 0, r.stderr
    assert list(json.loads(out.read_text())["clips"]) == ["xvector_4090__p001__nfe20", "xvector_4090__p001__nfe4"]


def test_cli_manifest_with_seeds_and_speakers(wav_with_cache, tmp_path):
    """Same prompt and NFE at two seeds and two speakers: four distinct clips, none overwritten."""
    wav, out = wav_with_cache
    m = tmp_path / "manifest.csv"
    rows = [f"{wav.name},{KETTLE},p001,4,{seed},{spk}" for seed in (0, 1) for spk in ("a", "b")]
    m.write_text("audio_path,text,prompt_id,nfe,seed,speaker_id\n" + "\n".join(rows) + "\n")
    r = run_cli("--manifest", m, "--run-id", "r", "--out", out)
    assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text())
    assert sorted(d["clips"]) == ["r__p001__nfe4__seed0__spka", "r__p001__nfe4__seed0__spkb",
                                  "r__p001__nfe4__seed1__spka", "r__p001__nfe4__seed1__spkb"]
    assert d["clips"]["r__p001__nfe4__seed0__spkb"]["seed"] == 0
    assert d["clips"]["r__p001__nfe4__seed0__spkb"]["speaker_id"] == "b"
    assert d["key"] == "run_id__prompt_id__nfe[__seedN][__spkID]"


def test_cli_manifest_without_seed_keeps_old_header(wav_with_cache, tmp_path):
    wav, out = wav_with_cache
    m = tmp_path / "manifest.csv"
    m.write_text(f"audio_path,text,prompt_id,nfe,seed\n{wav.name},{KETTLE},p001,4,\n")   # empty seed cell
    r = run_cli("--manifest", m, "--run-id", "r", "--out", out)
    assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text())
    assert list(d["clips"]) == ["r__p001__nfe4"] and d["key"] == "run_id__prompt_id__nfe"
    assert "seed" not in d["clips"]["r__p001__nfe4"]


def test_cli_rejects_bad_seed_speaker_and_double_underscore(wav_with_cache, tmp_path):
    wav, out = wav_with_cache
    cases = [("seed,speaker_id", "x1,a", "not an integer"),
             ("seed,speaker_id", "1,a b", "speaker_id"),
             ("seed,speaker_id", "1,a__b", "speaker_id")]
    for cols, vals, msg in cases:
        m = tmp_path / "bad.csv"
        m.write_text(f"audio_path,text,prompt_id,nfe,{cols}\n{wav.name},{KETTLE},p001,4,{vals}\n")
        r = run_cli("--manifest", m, "--run-id", "r", "--out", out)
        assert r.returncode == 2 and msg in r.stderr, (vals, r.stderr)
    m = tmp_path / "bad.csv"
    m.write_text(f"audio_path,text,prompt_id,nfe\n{wav.name},{KETTLE},p__001,4\n")
    r = run_cli("--manifest", m, "--run-id", "r", "--out", out)
    assert r.returncode == 2 and "contains '__'" in r.stderr
    r = run_cli("--wav", wav, "--text", KETTLE, "--run-id", "r", "--prompt-id", "p001", "--nfe", 4,
                "--seed", "7", "--speaker-id", "v1", "--out", out)
    assert r.returncode == 0, r.stderr
    assert "r__p001__nfe4__seed7__spkv1" in json.loads(out.read_text())["clips"]


def test_cli_refuses_other_asr_model(wav_with_cache):
    wav, out = wav_with_cache
    out.write_text(json.dumps({"asr": {**ASR_SETTINGS, "model": "large-v3"}, "clips": {}}))
    r = run_cli("--wav", wav, "--text", KETTLE, "--run-id", "r1", "--prompt-id", "p001", "--nfe", 4, "--out", out)
    assert r.returncode == 2 and "different ASR settings" in r.stderr


def test_cli_bad_input(wav_with_cache, tmp_path):
    wav, out = wav_with_cache
    r = run_cli("--wav", wav, "--text", KETTLE, "--prompt-id", "p001", "--nfe", 4, "--out", out)
    assert r.returncode == 2 and "--run-id" in r.stderr
    r = run_cli("--wav", tmp_path / "missing.wav", "--text", KETTLE, "--run-id", "r", "--prompt-id", "p", "--nfe", 4,
                "--out", out)
    assert r.returncode == 2 and "audio not found" in r.stderr
    m = tmp_path / "dup.csv"
    m.write_text(f"audio_path,text,prompt_id,nfe\n{wav.name},{KETTLE},p001,4\n{wav.name},{KETTLE},p001,4\n")
    r = run_cli("--manifest", m, "--run-id", "r", "--out", out)
    assert r.returncode == 2 and "duplicate key" in r.stderr
