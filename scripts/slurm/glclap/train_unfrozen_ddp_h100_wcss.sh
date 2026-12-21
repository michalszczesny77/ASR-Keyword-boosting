#!/usr/bin/env bash

#SBATCH --job-name=glclap-unfrozen-ddp-4xh100
#SBATCH --gres=gpu:hopper:4
#SBATCH --mem=192G
#SBATCH --cpus-per-task=24
#SBATCH --time=12:00:00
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

mkdir -p "${OUTPUT_ROOT}/unfrozen_ddp_h100/logs"
mkdir -p "${CHECKPOINT_DIR}/unfrozen_ddp_h100"

echo "Hostname: $(hostname)"
echo "Started: $(date)"
echo "Repo dir: ${REPO_DIR}"
echo "Shared storage base: ${PROJECT_ROOT}"
echo "GPUs requested: 4"

apptainer exec --nv \
  -B "${BIND_MOUNT}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${LIBS_ROOT}/pylibs310" \
  --env PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  --env PYTHONUNBUFFERED=1 \
  --env OMP_NUM_THREADS=1 \
  --env MKL_NUM_THREADS=1 \
  --env NCCL_DEBUG=WARN \
  --env NCCL_IB_DISABLE=1 \
  --env NCCL_P2P_LEVEL=NVL \
  --env NCCL_SOCKET_IFNAME=lo \
  --env WANDB_DIR="${HOME}" \
  "${CONTAINER}" bash -c '
    cd '"${REPO_DIR}"'

    echo "Python: $(python3 --version)"
    nvidia-smi

    python3 -m torch.distributed.run \
      --standalone \
      --nproc_per_node=4 \
      -m src.glclap.training.main_unfrozen \
      --config configs/glclap/hardware/unfrozen_ddp_h100_wcss.yaml \
      --device cuda \
      --local-files-only \
      "$@"
  ' _ "$@"
