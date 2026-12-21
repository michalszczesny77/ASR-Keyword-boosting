#!/usr/bin/env bash

#SBATCH --job-name=kb-gate-earnings22
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=${LOG_DIR}/kb-gate-earnings22_%j.out
#SBATCH --error=${LOG_DIR}/kb-gate-earnings22_%j.err
#SBATCH --extra=FORCE_RM_TMPDIR

# Pre-flight sanity gate on ~300 chunked Earnings-22 segments, run BEFORE the
# full no_prompt/oracle ASR run. A blocking failure exits non-zero so a chained
# `--dependency=afterok` ASR job will not start. Verifies keyword density,
# oracle=GT invariant, no_prompt empty, random=K distinct, audio<->ref sanity,
# and that spaCy en_core_web_md actually loads (no silent lemmatizer fallback).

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
EARNINGS22_PARQUET_DIR="${DATA_ROOT}/earnings22/parquet"
OUT_DIR="${OUTPUT_ROOT}/baseline_keyword_biasing"
KEYWORDS="${OUT_DIR}/keywords_earnings22_rare.json"
NUM_SAMPLES="${1:-300}"

if [ -f "${LIBS_ROOT}/pylibs310-asr.tar.gz" ]; then
  PYLIBS_TARBALL="${LIBS_ROOT}/pylibs310-asr.tar.gz"
elif [ -f "${HOME}/pylibs310-asr.tar.gz" ]; then
  PYLIBS_TARBALL="${HOME}/pylibs310-asr.tar.gz"
else
  echo "ERROR: pylibs310-asr.tar.gz not found under LIBS_ROOT or HOME" >&2
  exit 1
fi
PYLIBS_ASR_DIR="${TMPDIR}/pylibs310-asr"

mkdir -p "${LOG_DIR}"
cd "${WORKDIR}"

echo "Hostname: $(hostname)"
echo "Started: $(date)"
echo "Keywords: ${KEYWORDS}"
echo "Parquet:  ${EARNINGS22_PARQUET_DIR}"
echo "Samples:  ${NUM_SAMPLES}"

echo ""
echo "=== Extracting pylibs310-asr tarball to ${TMPDIR} ==="
tar -xzf "${PYLIBS_TARBALL}" -C "${TMPDIR}"

export XDG_CACHE_HOME="${TMPDIR}/cache"
mkdir -p "${XDG_CACHE_HOME}"

apptainer exec \
  -B "${BIND_MOUNT}" \
  -B "${HOME}:${HOME}" \
  -B "${TMPDIR}:${TMPDIR}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${LIBS_ROOT}/pylibs310:${PYLIBS_ASR_DIR}:${WORKDIR}" \
  --env NLTK_DATA="${PYLIBS_ASR_DIR}/nltk_data" \
  --env EARNINGS22_PARQUET_DIR="${EARNINGS22_PARQUET_DIR}" \
  --env XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
  --env PYTHONUNBUFFERED=1 \
  "${CONTAINER}" python -m src.keyword_biasing.inference.preflight_gate \
    --keywords "${KEYWORDS}" \
    --parquet-dir "${EARNINGS22_PARQUET_DIR}" \
    --config chunked \
    --split test \
    --num-samples "${NUM_SAMPLES}" \
    --random-k 10 \
    --seed 42

echo ""
echo "Gate passed. Finished: $(date)"
