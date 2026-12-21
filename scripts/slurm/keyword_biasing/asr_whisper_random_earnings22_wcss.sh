#!/usr/bin/env bash

#SBATCH --job-name=asr-whisper-random-earnings22
#SBATCH --gres=gpu:hopper:1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=${LOG_DIR}/asr-whisper-random-earnings22_%j.out
#SBATCH --error=${LOG_DIR}/asr-whisper-random-earnings22_%j.err
#SBATCH --extra=FORCE_RM_TMPDIR

# Pivot v1 Phase 2: Whisper-large-v3 ASR on full Earnings-22, random K keywords per sample.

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
EARNINGS22_PARQUET_DIR="${TMPDIR}/e22_parquet"  # staged to scratch ($HOME quota can't hold the ~26G audio)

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

# NUM_SAMPLES>0 -> smoke run to a separate _smoke output (so it never contaminates
# the full-run JSONL via the resume-by-sample_id path). Default -1 = full dataset.
NUM_SAMPLES="${NUM_SAMPLES:--1}"
SKIP_FIRST="${SKIP_FIRST:-0}"
OUT_TAG="${OUT_TAG:-}"   # caller may set e.g. _shard0of2 for contiguous-range sharding
if [ -z "${OUT_TAG}" ] && [ "${NUM_SAMPLES}" -gt 0 ] 2>/dev/null; then OUT_TAG="_smoke${NUM_SAMPLES}"; fi

echo "Hostname: $(hostname)"
echo "Started: $(date)"
nvidia-smi | head -20 || echo "nvidia-smi failed"

echo ""
echo "=== Extracting pylibs310-asr tarball to ${TMPDIR} ==="
mkdir -p "${PYLIBS_ASR_DIR}"
tar -xzf "${PYLIBS_TARBALL}" -C "${TMPDIR}"

echo ""
echo "=== Staging chunked Earnings-22 parquet to scratch ${EARNINGS22_PARQUET_DIR} ==="
mkdir -p "${EARNINGS22_PARQUET_DIR}"
apptainer exec \
  -B "${BIND_MOUNT}" \
  -B "${HOME}:${HOME}" \
  -B "${TMPDIR}:${TMPDIR}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${LIBS_ROOT}/pylibs310:${PYLIBS_ASR_DIR}" \
  --env HF_HUB_ENABLE_HF_TRANSFER=0 \
  --env HF_HUB_DOWNLOAD_TIMEOUT=60 \
  --env HF_HUB_CACHE="${TMPDIR}/hf_stage" \
  --env XDG_CACHE_HOME="${TMPDIR}/cache" \
  --env STAGE_DIR="${EARNINGS22_PARQUET_DIR}" \
  "${CONTAINER}" python3 - <<'PYEOF'
import os, glob, time
from huggingface_hub import snapshot_download
target = os.environ["STAGE_DIR"]
for attempt in range(8):
    try:
        snapshot_download(repo_id="distil-whisper/earnings22", repo_type="dataset",
            revision="refs/convert/parquet", allow_patterns=["chunked/test/*.parquet"],
            local_dir=target, local_dir_use_symlinks=False, max_workers=8)
        break
    except Exception as e:
        print(f"stage attempt {attempt}: {type(e).__name__}: {e}", flush=True); time.sleep(15)
else:
    raise SystemExit("parquet staging failed after 8 attempts")
shards = glob.glob(os.path.join(target, "chunked/test/*.parquet"))
print(f"staged {len(shards)} chunked shards", flush=True)
assert shards, "no shards staged"
PYEOF
echo "staged parquet size:"; du -sh "${EARNINGS22_PARQUET_DIR}" 2>/dev/null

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
    --prompt-config random \
    --dataset earnings22 \
    --earnings22-config chunked \
    --earnings22-split test \
    --earnings22-cache-dir "${EARNINGS22_DIR}" \
    --earnings22-parquet-dir "${EARNINGS22_PARQUET_DIR}" \
    --keywords "${OUT_DIR}/keywords_earnings22_rare.json" \
    --output "${OUT_DIR}/asr_whisper_random_earnings22_rare${OUT_TAG}.jsonl" \
    --num-samples "${NUM_SAMPLES}" \
    --skip-first "${SKIP_FIRST}" \
    --random-k 10 \
    --seed 42

echo ""
echo "Finished: $(date)"
