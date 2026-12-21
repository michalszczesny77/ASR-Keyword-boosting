#!/usr/bin/env bash

#SBATCH --job-name=glclap-unfrozen-pilot-h100
#SBATCH --gres=gpu:hopper:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=6
#SBATCH --time=36:00:00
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

mkdir -p "${OUTPUT_ROOT}/unfrozen_pilot_h100/logs"
mkdir -p "${CHECKPOINT_DIR}/unfrozen_pilot_h100"

echo "Hostname: $(hostname)"
echo "Started: $(date)"
echo "Repo dir: ${REPO_DIR}"
echo "Shared storage base: ${PROJECT_ROOT}"

apptainer exec --nv \
  -B "${BIND_MOUNT}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${LIBS_ROOT}/pylibs310" \
  --env PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  --env PYTHONUNBUFFERED=1 \
  --env OMP_NUM_THREADS=1 \
  --env MKL_NUM_THREADS=1 \
  "${CONTAINER}" bash -c '
    cd '"${REPO_DIR}"'

    echo "Python: $(python3 --version)"
    nvidia-smi

    python3 -m src.glclap.training.main_unfrozen \
      --config configs/glclap/hardware/unfrozen_pilot_h100_wcss.yaml \
      --device cuda \
      --local-files-only \
      "$@"
  ' _ "$@"
