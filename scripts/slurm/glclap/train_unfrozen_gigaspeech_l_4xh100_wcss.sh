#!/usr/bin/env bash

#SBATCH --job-name=glclap-unfrozen-gigaspeech-l-4xh100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:hopper:4,storage:local:2000G
#SBATCH --mem=192G
#SBATCH --cpus-per-task=24
#SBATCH --time=2-00:00:00
#SBATCH --output=${LOG_DIR}/glclap-unfrozen-gigaspeech-l-4xh100_%j.out
#SBATCH --error=${LOG_DIR}/glclap-unfrozen-gigaspeech-l-4xh100_%j.err
#SBATCH --extra=FORCE_RM_TMPDIR

# GigaSpeech subset L (~2500h) unfrozen finetuning, 4xH100 single node.
#
# KEY DIFFERENCE vs train_unfrozen_ddp_h100_wcss.sh: the L dataset (~336GB staged)
# is STAGED TO NODE-LOCAL SCRATCH ($TMPDIR) inside the job, NOT shared storage/$HOME (both
# quota-blocked). NOTE: $TMPDIR defaults to only ~200GB; the big local NVMe is a
# requestable gres, so this job asks --gres=...,storage:local:2000G (the HF download
# cache + the save_to_disk copy coexist at ~900GB peak during staging; node has 7TB).
# The job:
#   1. downloads L to $TMPDIR via save_to_disk (the layout GigaSpeechDataset reads)
#   2. caches the index JSON to $HOME so re-runs skip the multi-minute index scan
#   3. patches data.root -> $TMPDIR (absolute) in a copy of the L config
#   4. torchrun --standalone --nproc_per_node=4 main_unfrozen on the staged data
#   5. checkpoints (best+last) -> persistent $HOME outputs dir (the shared storage filesystem at hard cap)
#
# Resumable: resume_from_last=true in the config; checkpoints persist on $HOME so a
# re-submitted job re-stages data but resumes optimizer/model from last.pt. Pass
# extra flags through (e.g. --no-resume) as trailing args.
#
# Sanity (job 5265890, 2026-05-31): 4xH100 batch=64/GPU peak VRAM 45GB, train_batch_mean
# 2.26s, ~442 audio-sec/sec -> L ~2500h ~= 5.7h/epoch, 6 epochs ~34h train + ~1h staging.
# --time=2-00:00:00 (48h) leaves buffer; resume_from_last recovers on re-submit if it overruns.
#
# Required env (export before sbatch):
#   HF_TOKEN=<HuggingFace token with speechcolab/gigaspeech access>
# Submit with:
#   sbatch --export=ALL,HF_TOKEN=$HF_TOKEN scripts/slurm/glclap/train_unfrozen_gigaspeech_l_4xh100_wcss.sh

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

if [ -z "${HF_TOKEN:-}" ] && [ -z "${HUGGING_FACE_HUB_TOKEN:-}" ]; then
  echo "FAIL[token]: HF_TOKEN not set. speechcolab/gigaspeech is gated." >&2
  echo "Re-submit with: sbatch --export=ALL,HF_TOKEN=\$HF_TOKEN ${BASH_SOURCE[0]}" >&2
  exit 2
fi
HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN}}"

REPO_DIR="${PROJECT_ROOT}"
CONTAINER="${CONTAINER_IMAGE}"
CONFIG_PATH="configs/glclap/hardware/unfrozen_gigaspeech_l_4xh100_wcss.yaml"

GS_SUBSET="${GS_SUBSET:-l}"

OUTPUT_DIR="${OUTPUT_ROOT}/unfrozen_gigaspeech_l_v1"
CHECKPOINTS_DIR="${OUTPUT_DIR}/checkpoints"
LOGS_DIR="${OUTPUT_DIR}/logs"
INDEX_CACHE_DIR="${OUTPUT_ROOT}/gigaspeech_l_index_cache"

SCRATCH_DATA="${TMPDIR}/gigaspeech_l"
GIGASPEECH_LIBS="${TMPDIR}/gigaspeech_libs"
PIP_CACHE="${TMPDIR}/pip"
HF_HOME_DIR="${TMPDIR}/hf"
HF_DATASETS_CACHE="${TMPDIR}/hf_datasets"
XDG_CACHE_HOME_DIR="${TMPDIR}/cache"
PATCHED_CONFIG="${TMPDIR}/gigaspeech_l_config.yaml"

mkdir -p "${SCRATCH_DATA}" "${GIGASPEECH_LIBS}" "${PIP_CACHE}" "${HF_HOME_DIR}" \
  "${HF_DATASETS_CACHE}" "${XDG_CACHE_HOME_DIR}" \
  "${CHECKPOINTS_DIR}" "${LOGS_DIR}" "${INDEX_CACHE_DIR}" "${LOG_DIR}"

cd "${REPO_DIR}"

echo "Hostname: $(hostname)"
echo "Started: $(date)"
echo "Repo dir: ${REPO_DIR}"
echo "Subset: ${GS_SUBSET}"
echo "Scratch data dir: ${SCRATCH_DATA}"
echo "Checkpoints (persistent HOME): ${CHECKPOINTS_DIR}"
echo "Index cache (persistent HOME): ${INDEX_CACHE_DIR}"
echo "=== node-local scratch size ==="
df -h "${TMPDIR}" 2>&1 | tail -2

# ---------------------------------------------------------------------------
# install datasets libs to node-local scratch
# ---------------------------------------------------------------------------
echo ""
echo "=== installing datasets libs to node-local scratch ==="
LIBS_TARBALL="${LIBS_ROOT}/pylibs310/gigaspeech_libs.tar.gz"
if [ -f "${LIBS_TARBALL}" ]; then
  echo "restoring libs from shared storage tarball"
  tar -xzf "${LIBS_TARBALL}" -C "${GIGASPEECH_LIBS}" --strip-components=1 || NEED_PIP=1
else
  NEED_PIP=1
fi
if [ "${NEED_PIP:-0}" = "1" ]; then
  apptainer exec \
    -B "${BIND_MOUNT}" \
    -B "${TMPDIR}:${TMPDIR}" \
    --env PYTHONNOUSERSITE=1 \
    --env PIP_CACHE_DIR="${PIP_CACHE}" \
    --env HF_HOME="${HF_HOME_DIR}" \
    --env HF_TOKEN="${HF_TOKEN}" \
    --env HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}" \
    "${CONTAINER}" pip install --target "${GIGASPEECH_LIBS}" --no-warn-script-location --timeout 120 --retries 8 \
      "datasets==2.21.0" "huggingface_hub>=0.23.0,<1.0" "numpy<2" "tqdm" "soundfile" "librosa" "hf_transfer"
fi
du -sh "${GIGASPEECH_LIBS}" 2>&1 || true

# ---------------------------------------------------------------------------
# STAGE: download L to $TMPDIR via save_to_disk (skip splits already staged)
# ---------------------------------------------------------------------------
echo ""
echo "=== STAGE: download GigaSpeech ${GS_SUBSET} to scratch (save_to_disk layout) ==="
apptainer exec \
  -B "${BIND_MOUNT}" \
  -B "${TMPDIR}:${TMPDIR}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${GIGASPEECH_LIBS}:${LIBS_ROOT}/pylibs310:${REPO_DIR}" \
  --env HF_HOME="${HF_HOME_DIR}" \
  --env HF_DATASETS_CACHE="${HF_DATASETS_CACHE}" \
  --env XDG_CACHE_HOME="${XDG_CACHE_HOME_DIR}" \
  --env HF_TOKEN="${HF_TOKEN}" \
  --env HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}" \
  --env HF_HUB_DISABLE_XET=1 \
  --env HF_HUB_ENABLE_HF_TRANSFER=1 \
  --env HF_HUB_DOWNLOAD_TIMEOUT=60 \
  --env PYTHONUNBUFFERED=1 \
  --env KB_TARGET_DIR="${SCRATCH_DATA}" \
  --env KB_SUBSET="${GS_SUBSET}" \
  --env KB_CACHE_DIR="${HF_DATASETS_CACHE}" \
  "${CONTAINER}" python3 - <<'PYEOF'
import os
import time

from datasets import load_dataset
from huggingface_hub import whoami

target = os.environ["KB_TARGET_DIR"]
subset = os.environ["KB_SUBSET"]
cache_dir = os.environ["KB_CACHE_DIR"]
token = os.environ.get("HF_TOKEN")

print("=== HF auth probe ===")
print(whoami(token=token))

def stage_split(split):
    out = os.path.join(target, split)
    if os.path.exists(os.path.join(out, "dataset_info.json")):
        print(f"split={split} already staged at {out}, skipping", flush=True)
        return
    last = None
    for attempt in range(1, 9):
        try:
            t0 = time.time()
            ds = load_dataset(
                "speechcolab/gigaspeech",
                subset,
                split=split,
                cache_dir=cache_dir,
                token=token,
                trust_remote_code=True,
            )
            os.makedirs(out, exist_ok=True)
            ds.save_to_disk(out)
            print(f"saved split={split} n={len(ds)} elapsed={(time.time()-t0)/60:.1f}min attempt={attempt} -> {out}", flush=True)
            return
        except Exception as e:
            last = e
            print(f"WARN: split={split} attempt {attempt}/8 failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(min(60 * attempt, 300))
    raise RuntimeError(f"staging split={split} failed after 8 attempts: {last}")

# Resilient to transient HF connection drops (ChunkedEncodingError): each retry
# resumes from the scratch HF cache (completed shards skipped); hf_transfer adds
# chunk-level resume on large shards.
for split in ("train", "validation", "test"):
    stage_split(split)

print("=== all splits staged to scratch ===")
PYEOF
echo "=== staged bytes on scratch ==="
du -sh "${SCRATCH_DATA}" 2>&1 || true

# ---------------------------------------------------------------------------
# patch config -> scratch data root (absolute) + HOME index cache
# ---------------------------------------------------------------------------
echo ""
echo "=== patching config -> scratch data root ==="
sed \
  -e "s|^  root: .*|  root: ${SCRATCH_DATA}|" \
  -e "s|^  index_cache_path: .*|  index_cache_path: ${INDEX_CACHE_DIR}/index_cache_{split}.json|" \
  -e "s|^  data_root: .*|  data_root: ${SCRATCH_DATA}|" \
  -e "s|^  checkpoints_dir: .*|  checkpoints_dir: ${CHECKPOINTS_DIR}|" \
  -e "s|^  output_root: .*|  output_root: ${OUTPUT_DIR}|" \
  -e "s|^  logs_dir: .*|  logs_dir: ${LOGS_DIR}|" \
  "${CONFIG_PATH}" > "${PATCHED_CONFIG}"
echo "patched config -> ${PATCHED_CONFIG}"
grep -E "^  (root|index_cache_path|data_root|checkpoints_dir):" "${PATCHED_CONFIG}" || true

# ---------------------------------------------------------------------------
# PRE-BUILD INDEX (single process) so the 4 torchrun ranks LOAD a warm, correct
# index cache instead of racing to build it concurrently. The index builder
# writes via a shared cache path; 4 ranks scanning + writing at once can corrupt
# the JSON -> DDP hang / mispaired audio-text. Building it once here (after
# staging, before torchrun) makes the cache fresh for all ranks. Mirrors the
# sanity job's single-process dataloader build preceding its torchrun smoke.
# ---------------------------------------------------------------------------
echo ""
echo "=== PRE-BUILD GigaSpeech index (single process; warms \$HOME index cache) ==="
apptainer exec \
  -B "${BIND_MOUNT}" \
  -B "${TMPDIR}:${TMPDIR}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${GIGASPEECH_LIBS}:${LIBS_ROOT}/pylibs310:${REPO_DIR}" \
  --env HF_HOME="${HF_HOME_DIR}" \
  --env HF_DATASETS_CACHE="${HF_DATASETS_CACHE}" \
  --env XDG_CACHE_HOME="${XDG_CACHE_HOME_DIR}" \
  --env HF_HUB_OFFLINE=1 \
  --env TRANSFORMERS_OFFLINE=1 \
  --env PYTHONUNBUFFERED=1 \
  --env KB_CONFIG="${PATCHED_CONFIG}" \
  "${CONTAINER}" python3 - <<'PYEOF'
import os
from src.common.config import load_config
from src.glclap.data.gigaspeech_dataset import build_gigaspeech_datasets

config = load_config(os.environ["KB_CONFIG"])
datasets = build_gigaspeech_datasets(config)
for name, ds in datasets.items():
    print(f"index ready: {name} n={len(ds)}", flush=True)
print("PRE-BUILD: all GigaSpeech indices cached single-process.", flush=True)
PYEOF

# ---------------------------------------------------------------------------
# TRAIN: torchrun 4xH100 single node DDP on staged data
# ---------------------------------------------------------------------------
echo ""
echo "=== TRAIN: torchrun 4xH100 single node ==="
apptainer exec --nv \
  -B "${BIND_MOUNT}" \
  -B "${TMPDIR}:${TMPDIR}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${GIGASPEECH_LIBS}:${LIBS_ROOT}/pylibs310:${REPO_DIR}" \
  --env PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  --env HF_HOME="${HF_HOME_DIR}" \
  --env HF_DATASETS_CACHE="${HF_DATASETS_CACHE}" \
  --env XDG_CACHE_HOME="${XDG_CACHE_HOME_DIR}" \
  --env HF_HUB_OFFLINE=1 \
  --env TRANSFORMERS_OFFLINE=1 \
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
      --config '"${PATCHED_CONFIG}"' \
      --device cuda \
      --local-files-only \
      "$@"
  ' _ "$@"

echo ""
echo "=== final checkpoints (persistent HOME) ==="
ls -la "${CHECKPOINTS_DIR}" 2>&1 || true
echo "Finished: $(date)"
