#!/usr/bin/env bash

#SBATCH --job-name=kb-extract-kl-earnings22
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=${LOG_DIR}/kb-extract-kl-earnings22_%j.out
#SBATCH --error=${LOG_DIR}/kb-extract-kl-earnings22_%j.err
#SBATCH --extra=FORCE_RM_TMPDIR

# Phase 0: extract keyword list (KL) from Earnings-22.
# Uses the `distil-whisper/earnings22` parquet mirror (the upstream
# `revdotcom/earnings22` loading script is broken - missing 5-gram LM repo).
# Only `test` split exists on the mirror. We use the `chunked` config so KL
# coverage is validated at the per-segment granularity the ASR eval runs on.
# Rarity fixed at zipf<4.5: zipf<4.0 left only ~18% of chunked segments with a
# keyword (too sparse to measure a biasing effect); 4.5 gives ~43%.
# Output: ${OUTPUT_ROOT}/baseline_keyword_biasing/keywords_earnings22.{json,csv}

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
OUT_DIR="${OUTPUT_ROOT}/baseline_keyword_biasing"
KEYWORDS_OUT="${OUT_DIR}/keywords_earnings22.json"

if [ -f "${LIBS_ROOT}/pylibs310-asr.tar.gz" ]; then
  PYLIBS_TARBALL="${LIBS_ROOT}/pylibs310-asr.tar.gz"
elif [ -f "${HOME}/pylibs310-asr.tar.gz" ]; then
  PYLIBS_TARBALL="${HOME}/pylibs310-asr.tar.gz"
else
  echo "ERROR: pylibs310-asr.tar.gz not found under LIBS_ROOT or HOME" >&2
  exit 1
fi
PYLIBS_ASR_DIR="${TMPDIR}/pylibs310-asr"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"
cd "${WORKDIR}"

echo "Hostname: $(hostname)"
echo "Started: $(date)"
echo "Earnings22 dir: ${EARNINGS22_DIR}"
echo "Output: ${KEYWORDS_OUT}"

echo ""
echo "=== Extracting pylibs310-asr tarball to ${TMPDIR} ==="
tar -xzf "${PYLIBS_TARBALL}" -C "${TMPDIR}"

export HF_HOME="${EARNINGS22_DIR}/_hf"
export HF_DATASETS_CACHE="${EARNINGS22_DIR}/_hf/datasets"
export HF_HUB_CACHE="${EARNINGS22_DIR}/_hf/hub"
export TRANSFORMERS_CACHE="${HF_HOME}"
export XDG_CACHE_HOME="${TMPDIR}/cache"
mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}" "${HF_HUB_CACHE}" "${XDG_CACHE_HOME}"

apptainer exec \
  -B "${BIND_MOUNT}" \
  -B "${HOME}:${HOME}" \
  -B "${TMPDIR}:${TMPDIR}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${LIBS_ROOT}/pylibs310:${PYLIBS_ASR_DIR}:${WORKDIR}" \
  --env NLTK_DATA="${PYLIBS_ASR_DIR}/nltk_data" \
  --env HF_HOME="${HF_HOME}" \
  --env HF_DATASETS_CACHE="${HF_DATASETS_CACHE}" \
  --env HF_HUB_CACHE="${HF_HUB_CACHE}" \
  --env TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}" \
  --env XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
  --env EARNINGS22_PARQUET_DIR="${EARNINGS22_PARQUET_DIR}" \
  --env PYTHONUNBUFFERED=1 \
  "${CONTAINER}" python -m src.keyword_biasing.data.extract_keywords \
    --dataset earnings22 \
    --earnings22-hf-path distil-whisper/earnings22 \
    --earnings22-split test \
    --earnings22-config chunked \
    --earnings22-cache-dir "${EARNINGS22_DIR}" \
    --earnings22-parquet-dir "${EARNINGS22_PARQUET_DIR}" \
    --output "${KEYWORDS_OUT}" \
    --rarity-zipf 4.5

echo ""
echo "=== KL summary ==="
apptainer exec \
  -B "${BIND_MOUNT}" \
  -B "${HOME}:${HOME}" \
  -B "${TMPDIR}:${TMPDIR}" \
  --env PYTHONNOUSERSITE=1 \
  "${CONTAINER}" python3 - <<PYEOF
import json
with open("${KEYWORDS_OUT}") as fh:
    payload = json.load(fh)
print(f"n_keywords:    {payload.get('n_keywords')}")
print(f"n_utterances:  {payload.get('n_utterances')}")
print(f"with keyword:  {payload.get('n_utterances_with_keyword')}")
print(f"coverage:      {payload.get('coverage'):.4f}")
warn = payload.get("coverage_warning")
if warn:
    print(f"WARNING:       {warn}")
print(f"first 10 kws:  {[k['lemma'] for k in payload.get('keywords', [])[:10]]}")
PYEOF

echo ""
echo "Finished: $(date)"
