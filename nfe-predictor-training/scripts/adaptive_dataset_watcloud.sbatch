#!/bin/bash -l
#SBATCH --job-name=adaptive-nfe-dataset
#SBATCH --partition=compute
#SBATCH --gres=shard:rtx_4090:16000
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%j-adaptive-dataset.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the collection bundle root}"

dataset="$PWD/runs/${ADAPTIVE_DATASET_RUN:-adaptive-dataset-smoke-v1}"
config="${ADAPTIVE_DATASET_CONFIG:-$PWD/nfe-predictor-training/configs/adaptive_dataset_smoke_v1.json}"
references="$HOME/watai_exp/experiments/my_files"
python="$HOME/miniforge3/envs/dots_tts/bin/python"
driver="$PWD/nfe-predictor-training/scripts/adaptive_dataset.py"

mkdir -p "$dataset/numba-cache"
export NUMBA_CACHE_DIR="$dataset/numba-cache"
export PYTHONPATH="$PWD/dots-runtime/src:$PWD/gpu-executor/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

status=0
"$python" -u "$driver" collect --config "$config" --out-dir "$dataset" --device cuda \
  --speaker "speaker-a=$references/abhi1.wav" \
  --speaker "speaker-b=$references/kevin1.wav" || status=$?
"$python" -u "$driver" report --config "$config" --out-dir "$dataset" || {
  if [[ "$status" -eq 0 ]]; then status=1; fi
}
exit "$status"
