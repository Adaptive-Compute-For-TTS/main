"""Run the patch pilot (generate_patch_pilot.py + score_patch_pilot.py) on Modal.

The image matches gpu-executor's pinned stack: dots.tts at the commit the hook patch targets, with
gpu-executor/patches/dots_tts_scheduler_hook.patch applied, plus adaptive_nfe, wav-validation and
the quality-evals worker requirements, all under gpu-executor/constraints.txt. Generation runs on a
GPU; scoring (CPU faster-whisper) runs on a CPU container. Runs live on a Modal volume, and the
pilot's own cache makes an interrupted run resumable with the same --run-name.

From the monorepo root (MODAL_PROFILE picks the workspace):

    modal run nfe-predictor-training/scripts/modal_patch_pilot.py --run-name pilot_smoke --smoke
    modal run nfe-predictor-training/scripts/modal_patch_pilot.py --run-name pilot_full
    modal volume get nfe-patch-pilot pilot_full/observations.provisional.jsonl ./

Labels come from --auto-provisional with Rababb's SAMPLE thresholds: exploratory and unapproved.
"""
from __future__ import annotations

from pathlib import Path
import subprocess

import modal

REMOTE = "/root/repo"
# Inside the container this file sits at /root/, so the repo root is only resolvable locally.
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path(REMOTE)
MODEL = "dots-studio/dots.tts-soar"
# Current main on Hugging Face as of 2026-11-27 (last modified 2026-08-11). Not team-confirmed.
MODEL_REVISION = "2f9b3e18d70d670d4c701da2dc55ded5755815ce"
# The dots.tts commit gpu-executor's hook patch applies to (gpu-executor/README.md, "Setup").
DOTS_REVISION = "3cb6f94a571097b500038f1619959075282c5c98"
GPU = "L40S"
# SAMPLE thresholds from PATCH_PILOT_README.md: not approved.
SAMPLE_THRESHOLDS = ("--max-wer", "0.10", "--max-cer", "0.10", "--max-wer-delta", "0.05", "--max-cer-delta", "0.03")
SMOKE_ARGS = ("--limit-prompts", "1", "--limit-seeds", "1", "--target-patches", "1", "--budgets", "4", "32")
IGNORE = [".venv", "**/.venv", "**/__pycache__", "runs", "**/*.egg-info", ".pytest_cache"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .pip_install("torch==2.8.0", "torchaudio==2.8.0")
    .add_local_file(REPO / "gpu-executor/constraints.txt", f"{REMOTE}/gpu-executor/constraints.txt", copy=True)
    .add_local_file(REPO / "gpu-executor/pyproject.toml", f"{REMOTE}/gpu-executor/pyproject.toml", copy=True)
    .add_local_dir(REPO / "gpu-executor/src", f"{REMOTE}/gpu-executor/src", copy=True, ignore=IGNORE)
    .add_local_dir(REPO / "gpu-executor/patches", f"{REMOTE}/gpu-executor/patches", copy=True)
    .add_local_dir(REPO / "wav-validation", f"{REMOTE}/wav-validation", copy=True, ignore=IGNORE)
    .add_local_file(REPO / "quality-evals/speaker_sim/requirements-worker.txt",
                    f"{REMOTE}/quality-evals/speaker_sim/requirements-worker.txt", copy=True)
    .run_commands(
        "git clone -q https://github.com/studio-dots-ai/dots.tts.git /root/dots.tts",
        f"git -C /root/dots.tts checkout -q {DOTS_REVISION}",
        f"git -C /root/dots.tts apply {REMOTE}/gpu-executor/patches/dots_tts_scheduler_hook.patch",
        f"pip install /root/dots.tts {REMOTE}/gpu-executor {REMOTE}/wav-validation "
        f"-r {REMOTE}/quality-evals/speaker_sim/requirements-worker.txt -c {REMOTE}/gpu-executor/constraints.txt",
        "python -c 'import dots_tts, adaptive_nfe, wav_validation, faster_whisper'",
    )
    .env({"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "HF_HOME": "/hf"})
    .add_local_dir(REPO / "nfe-predictor-training", f"{REMOTE}/nfe-predictor-training", ignore=IGNORE)
    .add_local_dir(REPO / "quality-evals", f"{REMOTE}/quality-evals", ignore=IGNORE)
)

app = modal.App("nfe-patch-pilot", image=image)
runs = modal.Volume.from_name("nfe-patch-pilot", create_if_missing=True)
hf_cache = modal.Volume.from_name("nfe-patch-pilot-hf", create_if_missing=True)
VOLUMES = {"/vol": runs, "/hf": hf_cache}


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REMOTE, check=True)


@app.function(gpu=GPU, volumes=VOLUMES, timeout=6 * 3600)
def generate(run_name: str, extra: list[str]) -> str:
    try:
        _run(["python", "nfe-predictor-training/scripts/generate_patch_pilot.py",
              "--model", MODEL, "--checkpoint-id", f"{MODEL}@{MODEL_REVISION}",
              "--out-dir", f"/vol/{run_name}", *extra])
    finally:
        runs.commit()
        hf_cache.commit()
    return f"/vol/{run_name}/observations.unscored.jsonl"


@app.function(cpu=8, memory=16384, volumes=VOLUMES, timeout=4 * 3600)
def score(run_name: str) -> str:
    runs.reload()
    try:
        _run(["python", "nfe-predictor-training/scripts/score_patch_pilot.py",
              "--input", f"/vol/{run_name}/observations.unscored.jsonl", *SAMPLE_THRESHOLDS,
              "--auto-provisional"])
    finally:
        runs.commit()
    return f"/vol/{run_name}/observations.provisional.jsonl"


@app.local_entrypoint()
def main(run_name: str, smoke: bool = False, step: str = "all") -> None:
    if step not in ("all", "generate", "score"):
        raise SystemExit("--step must be all, generate or score")
    if step in ("all", "generate"):
        print(generate.remote(run_name, list(SMOKE_ARGS) if smoke else []))
    if step in ("all", "score"):
        print(score.remote(run_name))
