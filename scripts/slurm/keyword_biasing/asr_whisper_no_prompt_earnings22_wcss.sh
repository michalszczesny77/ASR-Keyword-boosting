#!/usr/bin/env bash

#SBATCH --job-name=asr-whisper-no_prompt-earnings22
#SBATCH --gres=gpu:hopper:1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=${LOG_DIR}/asr-whisper-no_prompt-earnings22_%j.out
#SBATCH --error=${LOG_DIR}/asr-whisper-no_prompt-earnings22_%j.err
#SBATCH --extra=FORCE_RM_TMPDIR

# Pivot v1 Phase 2: Whisper-large-v3 ASR on full Earnings-22 (~119h), no_prompt baseline.
# RTF ~50x on H100 -> ~2.5h walltime; padded to 8h for safety.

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
TMPDIR="${TMPDIR:-/tmp}"

WORKDIR="${PROJECT_ROOT}"
CONTAINER="${CONTAINER_IMAGE}"
EARNINGS22_DIR="${DATA_ROOT}/earnings22"
EARNINGS22_PARQUET_DIR="${DATA_ROOT}/earnings22/parquet"

if [ -f "${LIBS_ROOT}/pylibs310-asr.tar.gz" ]; then
  PYLIBS_TARBALL="${LIBS_ROOT}/pylibs310-asr.tar.gz"
elif [ -f "${HOME}/pylibs310-asr.tar.gz" ]; then
  PYLIBS_TARBALL="${HOME}/pylibs310-asr.tar.gz"
else
  echo "ERROR: pylibs310-asr.tar.gz not found under LIBS_ROOT or HOME" >&2
  exit 1
fi
PYLIBS_ASR_DIR="${TMPDIR}/pylibs310-asr"

OUT_DIR="${OUTPUT_ROOT}/baseline_keyword_biasing"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"
cd "${WORKDIR}"

echo "Hostname: $(hostname)"
echo "Started: $(date)"
nvidia-smi | head -20 || echo "nvidia-smi failed"

echo ""
echo "=== Extracting pylibs310-asr tarball to ${TMPDIR} ==="
t0=$(date +%s)
mkdir -p "${PYLIBS_ASR_DIR}"
tar -xzf "${PYLIBS_TARBALL}" -C "${TMPDIR}"
t1=$(date +%s)
echo "Extracted in $((t1 - t0))s."

export HF_HOME="${EARNINGS22_DIR}/_hf"
export HF_DATASETS_CACHE="${EARNINGS22_DIR}/_hf/datasets"
export HF_HUB_CACHE="${TMPDIR}/hf/hub"
export TRANSFORMERS_CACHE="${TMPDIR}/hf"
export NEMO_CACHE_DIR="${TMPDIR}/nemo"
export TORCH_HOME="${TMPDIR}/torch"
export XDG_CACHE_HOME="${TMPDIR}/cache"
mkdir -p "${HF_HOME}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${NEMO_CACHE_DIR}" "${TORCH_HOME}" "${XDG_CACHE_HOME}"

apptainer exec --nv \
  -B "${BIND_MOUNT}" \
  -B "${HOME}:${HOME}" \
  -B "${TMPDIR}:${TMPDIR}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${LIBS_ROOT}/pylibs310:${PYLIBS_ASR_DIR}:${WORKDIR}" \
  --env NLTK_DATA="${PYLIBS_ASR_DIR}/nltk_data" \
  --env HF_HOME="${HF_HOME}" \
  --env HF_HUB_CACHE="${HF_HUB_CACHE}" \
  --env HF_DATASETS_CACHE="${HF_DATASETS_CACHE}" \
  --env TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}" \
  --env NEMO_CACHE_DIR="${NEMO_CACHE_DIR}" \
  --env TORCH_HOME="${TORCH_HOME}" \
  --env XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
  --env EARNINGS22_PARQUET_DIR="${EARNINGS22_PARQUET_DIR}" \
  --env PYTHONUNBUFFERED=1 \
  "${CONTAINER}" python -m src.keyword_biasing.inference.run_asr \
    --config "${WORKDIR}/configs/keyword_biasing/baseline_keyword_biasing.yaml" \
    --model whisper \
    --prompt-config no_prompt \
    --dataset earnings22 \
    --earnings22-config chunked \
    --earnings22-split test \
    --earnings22-cache-dir "${EARNINGS22_DIR}" \
    --earnings22-parquet-dir "${EARNINGS22_PARQUET_DIR}" \
    --keywords "${OUT_DIR}/keywords_earnings22.json" \
    --output "${OUT_DIR}/asr_whisper_no_prompt_earnings22.jsonl" \
    --num-samples -1 \
    --seed 42

echo ""
echo "Finished: $(date)"
