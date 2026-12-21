#!/usr/bin/env bash

#SBATCH --job-name=kb-mini-experiment-glclap-earnings22
#SBATCH --gres=gpu:hopper:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=${LOG_DIR}/kb-mini-experiment-glclap-earnings22_%j.out
#SBATCH --error=${LOG_DIR}/kb-mini-experiment-glclap-earnings22_%j.err
#SBATCH --extra=FORCE_RM_TMPDIR

# Pivot v1 Phase 1: retriever smoke + top-K vs threshold sweep on Earnings-22 chunked
# test using the GigaSpeech-L-retrained GLCLAP retriever.
#
# Two jobs in one run:
#   (a) SANITY: retrieval F1 vs oracle keywords must be >> the 0.014 the
#       out-of-domain LibriSpeech retriever scored. If best F1 stays near floor,
#       the GigaSpeech checkpoint is garbage -> do NOT proceed to the ASR eval.
#   (b) DECISION: argmax-F1 over top_k {3,5,10,20} and threshold {0.1..0.9} picks
#       the retrieval mode + value for Phase 2b' (asr_whisper_glclap).
#
# Same Earnings-22 chunked test set the no_prompt/oracle/random baseline used.
#
# CONFIG must be the GigaSpeech-L hardware config: it carries the matching model
# arch (data2vec-audio-large + mbert, LOCAL shared storage paths, local_files_only=true,
# projection_dim=512). mini_experiment's _load_glclap rebuilds the model from this
# config (it ignores any config embedded in the checkpoint), so base_mvp (HF hub
# names) would fail under local_files_only / offline -> do NOT use it.
# build_glclap_model only reads the `model:` section (encoders + projection heads).
#
# Storage: the shared storage filesystem is at HARD CAP (0 bytes) -> any shared storage write = ENOSPC.
# KEYWORDS_JSON + OUT_JSON live under $HOME/outputs/baseline_keyword_biasing.
# The chunked parquet is staged to node-local $TMPDIR.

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
EARNINGS22_DIR="${TMPDIR}/earnings22"
EARNINGS22_PARQUET_DIR="${TMPDIR}/earnings22/parquet"

# Pylibs ASR tarball (spaCy + en_core_web_md + datasets + soundfile + nltk_data live here).
if [ -f "${LIBS_ROOT}/pylibs310-asr.tar.gz" ]; then
  PYLIBS_TARBALL="${LIBS_ROOT}/pylibs310-asr.tar.gz"
elif [ -f "${HOME}/pylibs310-asr.tar.gz" ]; then
  PYLIBS_TARBALL="${HOME}/pylibs310-asr.tar.gz"
else
  echo "ERROR: pylibs310-asr.tar.gz not found under LIBS_ROOT or HOME" >&2
  exit 1
fi
PYLIBS_ASR_DIR="${TMPDIR}/pylibs310-asr"

CHECKPOINT="${CHECKPOINT:-${CHECKPOINT_DIR}/unfrozen_gigaspeech_l_v1/checkpoints/best.pt}"
CONFIG="${CONFIG:-${WORKDIR}/configs/glclap/hardware/unfrozen_gigaspeech_l_4xh100_wcss.yaml}"

OUT_DIR="${OUTPUT_ROOT}/baseline_keyword_biasing"
KEYWORDS_JSON="${OUT_DIR}/keywords_earnings22.json"
OUT_JSON="${OUT_DIR}/mini_experiment_glclap_earnings22.json"

N_SAMPLES="${MINI_N_SAMPLES:-500}"
KEYWORD_SUBSET="${MINI_KEYWORD_SUBSET:-0}"   # 0 = full KL (no subset cap)
TOP_K="${MINI_TOP_K:-3,5,10,20}"
THRESHOLD="${MINI_THRESHOLD:-0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"
cd "${WORKDIR}"

echo "Hostname: $(hostname)"
echo "Started:  $(date)"
echo "Checkpoint: ${CHECKPOINT}"
echo "Config:     ${CONFIG}"
echo "Keywords:   ${KEYWORDS_JSON}"
echo "Output:     ${OUT_JSON}"
echo "Parquet (scratch): ${EARNINGS22_PARQUET_DIR}"
nvidia-smi | head -20 || echo "nvidia-smi failed"

for f in "${CHECKPOINT}" "${KEYWORDS_JSON}" "${CONFIG}"; do
  if [ ! -e "${f}" ]; then
    echo "MISSING: ${f}" >&2
    exit 1
  fi
done

echo ""
echo "=== Extracting pylibs310-asr tarball to ${TMPDIR} ==="
mkdir -p "${PYLIBS_ASR_DIR}"
tar -xzf "${PYLIBS_TARBALL}" -C "${TMPDIR}"

# Per-job HF cache on node-local scratch (avoid concurrent-job corruption + shared storage/$HOME).
export HF_HOME="${EARNINGS22_DIR}/_hf"
export HF_DATASETS_CACHE="${EARNINGS22_DIR}/_hf/datasets"
export HF_HUB_CACHE="${TMPDIR}/hf/hub"
export TRANSFORMERS_CACHE="${TMPDIR}/hf"
export TORCH_HOME="${TMPDIR}/torch"
export XDG_CACHE_HOME="${TMPDIR}/cache"
mkdir -p "${HF_HOME}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${TORCH_HOME}" "${XDG_CACHE_HOME}"

echo ""
echo "=== STAGE Earnings-22 chunked/test parquet to scratch (parquet was freed from \$HOME) ==="
mkdir -p "${EARNINGS22_PARQUET_DIR}"
apptainer exec \
  -B "${BIND_MOUNT}" \
  -B "${HOME}:${HOME}" \
  -B "${TMPDIR}:${TMPDIR}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${LIBS_ROOT}/pylibs310:${PYLIBS_ASR_DIR}:${WORKDIR}" \
  --env HF_HOME="${HF_HOME}" \
  --env HF_HUB_CACHE="${HF_HUB_CACHE}" \
  --env HF_DATASETS_CACHE="${HF_DATASETS_CACHE}" \
  --env HF_HUB_ENABLE_HF_TRANSFER=0 \
  --env HF_HUB_DOWNLOAD_TIMEOUT=60 \
  --env XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
  --env PYTHONUNBUFFERED=1 \
  --env TARGET_DIR="${EARNINGS22_PARQUET_DIR}" \
  "${CONTAINER}" python3 - <<'PYEOF'
import os, time, glob
from huggingface_hub import snapshot_download
target = os.environ["TARGET_DIR"]
last = None
for attempt in range(1, 7):
    try:
        snapshot_download(
            repo_id="distil-whisper/earnings22",
            repo_type="dataset",
            revision="refs/convert/parquet",
            allow_patterns=["chunked/test/*.parquet"],
            local_dir=target,
            local_dir_use_symlinks=False,
            max_workers=4,
        )
        n = len(glob.glob(os.path.join(target, "chunked", "test", "*.parquet")))
        print(f"staged {n} chunked/test parquet shards (attempt {attempt})", flush=True)
        if n == 0:
            raise RuntimeError("no parquet shards present after download")
        break
    except Exception as e:
        last = e
        print(f"WARN: earnings22 stage attempt {attempt}/6 failed: {type(e).__name__}: {e}", flush=True)
        time.sleep(min(30 * attempt, 180))
else:
    raise RuntimeError(f"earnings22 staging failed after 6 attempts: {last}")
PYEOF

echo ""
echo "=== RUN: mini_experiment (GLCLAP retrieval sweep) ==="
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
  --env TORCH_HOME="${TORCH_HOME}" \
  --env XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
  --env HF_HUB_OFFLINE=1 \
  --env TRANSFORMERS_OFFLINE=1 \
  --env PYTHONUNBUFFERED=1 \
  "${CONTAINER}" python -m src.keyword_biasing.inference.mini_experiment \
    --checkpoint "${CHECKPOINT}" \
    --config "${CONFIG}" \
    --keywords "${KEYWORDS_JSON}" \
    --dataset earnings22 \
    --earnings22-config chunked \
    --earnings22-split test \
    --earnings22-parquet-dir "${EARNINGS22_PARQUET_DIR}" \
    --output "${OUT_JSON}" \
    --n-samples "${N_SAMPLES}" \
    --keyword-subset-size "${KEYWORD_SUBSET}" \
    --top-k "${TOP_K}" \
    --threshold "${THRESHOLD}" \
    --device cuda \
    --seed 42

echo ""
echo "=== best_setting (top_k-vs-threshold decision) ==="
grep -A6 '"best_setting"' "${OUT_JSON}" || true
echo "Finished: $(date)"
