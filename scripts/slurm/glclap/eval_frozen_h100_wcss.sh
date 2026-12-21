#!/usr/bin/env bash

#SBATCH --job-name=glclap-frozen-eval-h100
#SBATCH --gres=gpu:hopper:1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=${LOG_DIR}/%x-%j.out

set -euo pipefail

# Configurable paths (override via environment variables for your cluster).
PROJECT_ROOT="${PROJECT_ROOT:-$HOME/ASR-Keyword-boosting}"
DATA_ROOT="${DATA_ROOT:-$HOME/data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/outputs}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$HOME/checkpoints}"
LOG_DIR="${LOG_DIR:-$HOME/logs}"
LIBS_ROOT="${LIBS_ROOT:-$HOME}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-/path/to/pytorch.sif}"
BIND_MOUNT="${BIND_MOUNT:-$HOME:$HOME}"

REPO_DIR="${PROJECT_ROOT}"
CONTAINER="${CONTAINER_IMAGE}"
CHECKPOINT="${CHECKPOINT_DIR}/frozen_v1_best.pt"

mkdir -p "${OUTPUT_ROOT}/frozen_v1/logs"
mkdir -p "${OUTPUT_ROOT}/frozen_v1/eval_results"

echo "Hostname: $(hostname)"
echo "Started: $(date)"
echo "Repo dir: ${REPO_DIR}"
echo "Checkpoint: ${CHECKPOINT}"

if [ ! -f "${CHECKPOINT}" ]; then
    echo "ERROR: Checkpoint not found: ${CHECKPOINT}"
    exit 1
fi

apptainer exec --nv \
  -B "${BIND_MOUNT}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${LIBS_ROOT}/pylibs310" \
  --env PYTHONUNBUFFERED=1 \
  --env OMP_NUM_THREADS=1 \
  --env MKL_NUM_THREADS=1 \
  "${CONTAINER}" bash -c '
    cd '"${REPO_DIR}"'

    echo "Python: $(python3 --version)"
    nvidia-smi

    python3 -m src.glclap.inference.eval_retrieval \
      --config configs/glclap/hardware/frozen_pilot_h100_wcss.yaml \
      --checkpoint '"${CHECKPOINT}"' \
      --model-tag frozen_v1 \
      --output-json '"${OUTPUT_ROOT}"'/frozen_v1/eval_results/frozen_v1.json \
      --num-samples 0 \
      --num-positive 5 \
      --num-negative 95 \
      --negative-source same-speaker \
      --min-audio-seconds 10 \
      --threshold 0.5 \
      --device cuda \
      "$@"
  ' _ "$@"

echo "Finished: $(date)"
echo ""
echo "Results saved to: ${OUTPUT_ROOT}/frozen_v1/eval_results/frozen_v1.json"
echo "To download: scp <cluster>:${OUTPUT_ROOT}/frozen_v1/eval_results/frozen_v1.json eval_results/"
