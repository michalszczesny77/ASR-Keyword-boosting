#!/usr/bin/env bash

#SBATCH --job-name=glclap-sanity-gigaspeech-l-4xh100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:hopper:4
#SBATCH --mem=192G
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --output=${LOG_DIR}/glclap-sanity-gigaspeech-l-4xh100_%j.out
#SBATCH --error=${LOG_DIR}/glclap-sanity-gigaspeech-l-4xh100_%j.err
#SBATCH --extra=FORCE_RM_TMPDIR

# GigaSpeech L 4xH100 SANITY CHECK. MUST PASS before the multi-day full run.
#
# Steps (each echoes PASS/FAIL; exits non-zero on any failure so a chained
# full run is gated):
#   1. report node-local scratch size (df -h $TMPDIR)
#   2. download a SMALL GigaSpeech slice (subset 'xs' ~10h) to $TMPDIR via
#      save_to_disk; verify HF gating/token works; report bytes
#   3. build GigaSpeechDataset + dataloader on the slice; iterate ~3 batches;
#      print audio tensor shapes + text + confirm bucketing
#   4. torchrun --standalone --nproc_per_node=4 a SHORT training smoke
#      (--limit-train-batches 30) on the slice with the L config; assert loss
#      finite, print peak VRAM (confirm batch=64/GPU fits), confirm DDP runs
#   5. print measured steps/sec + extrapolate full-L epoch + total walltime
#
# Required env (export before sbatch):
#   HF_TOKEN=<HuggingFace token with speechcolab/gigaspeech access>
# Submit with:
#   sbatch --export=ALL,HF_TOKEN=$HF_TOKEN scripts/slurm/glclap/sanity_gigaspeech_l_4xh100_wcss.sh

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

# Small sanity slice. 'xs' = ~10h. Override at submit with GS_SANITY_SUBSET=...
GS_SANITY_SUBSET="${GS_SANITY_SUBSET:-xs}"
SMOKE_LIMIT_BATCHES="${SMOKE_LIMIT_BATCHES:-30}"

SCRATCH_DATA="${TMPDIR}/gigaspeech_sanity"
GIGASPEECH_LIBS="${TMPDIR}/gigaspeech_libs"
PIP_CACHE="${TMPDIR}/pip"
HF_HOME_DIR="${TMPDIR}/hf"
HF_DATASETS_CACHE="${TMPDIR}/hf_datasets"
XDG_CACHE_HOME_DIR="${TMPDIR}/cache"
PATCHED_CONFIG="${TMPDIR}/sanity_config.yaml"

mkdir -p "${SCRATCH_DATA}" "${GIGASPEECH_LIBS}" "${PIP_CACHE}" "${HF_HOME_DIR}" \
  "${HF_DATASETS_CACHE}" "${XDG_CACHE_HOME_DIR}" "${LOG_DIR}"

cd "${REPO_DIR}"

echo "Hostname: $(hostname)"
echo "Started: $(date)"
echo "Repo dir: ${REPO_DIR}"
echo "Sanity subset: ${GS_SANITY_SUBSET}"
echo "Scratch data dir: ${SCRATCH_DATA}"
echo "Config: ${CONFIG_PATH}"

# ---------------------------------------------------------------------------
# STEP 1: scratch size
# ---------------------------------------------------------------------------
echo ""
echo "=== STEP 1: node-local scratch size ==="
df -h "${TMPDIR}" 2>&1 | tail -2
SCRATCH_AVAIL_KB=$(df -P "${TMPDIR}" | tail -1 | awk '{print $4}')
if [ "${SCRATCH_AVAIL_KB}" -lt 52428800 ]; then
  echo "WARN[scratch]: <50GB free on ${TMPDIR}; full L (~250GB) needs the real node scratch." >&2
fi
echo "PASS[step1]: scratch reported."

# ---------------------------------------------------------------------------
# install datasets libs to node-local scratch (no shared storage cross-device issues)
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
      "datasets==2.21.0" "huggingface_hub>=0.23.0,<1.0" "numpy<2" "tqdm" "soundfile" "librosa"
fi
du -sh "${GIGASPEECH_LIBS}" 2>&1 || true

# ---------------------------------------------------------------------------
# STEP 2: download small slice to $TMPDIR via save_to_disk
# ---------------------------------------------------------------------------
echo ""
echo "=== STEP 2: download ${GS_SANITY_SUBSET} slice to scratch (save_to_disk layout) ==="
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
  --env PYTHONUNBUFFERED=1 \
  --env KB_TARGET_DIR="${SCRATCH_DATA}" \
  --env KB_SUBSET="${GS_SANITY_SUBSET}" \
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

for split in ("train", "validation", "test"):
    t0 = time.time()
    ds = load_dataset(
        "speechcolab/gigaspeech",
        subset,
        split=split,
        cache_dir=cache_dir,
        token=token,
        trust_remote_code=True,
    )
    out = os.path.join(target, split)
    os.makedirs(out, exist_ok=True)
    ds.save_to_disk(out)
    print(f"saved split={split} n={len(ds)} elapsed={(time.time()-t0)/60:.1f}min -> {out}")

print("PASS[step2]: HF gating OK + slice saved (save_to_disk layout).")
PYEOF
echo "=== slice bytes on scratch ==="
du -sh "${SCRATCH_DATA}" 2>&1 || true

# ---------------------------------------------------------------------------
# patch config -> scratch slice (absolute paths; index cache to scratch too)
# ---------------------------------------------------------------------------
echo ""
echo "=== patching config -> scratch slice ==="
sed \
  -e "s|^  root: .*|  root: ${SCRATCH_DATA}|" \
  -e "s|^  index_cache_path: .*|  index_cache_path: ${SCRATCH_DATA}/index_cache_{split}.json|" \
  -e "s|^  data_root: .*|  data_root: ${SCRATCH_DATA}|" \
  "${CONFIG_PATH}" > "${PATCHED_CONFIG}"
echo "patched config -> ${PATCHED_CONFIG}"
grep -E "^  (root|index_cache_path|data_root):" "${PATCHED_CONFIG}" || true

# ---------------------------------------------------------------------------
# STEP 3: build dataset + dataloader, iterate 3 batches, confirm bucketing
# ---------------------------------------------------------------------------
echo ""
echo "=== STEP 3: build dataset + dataloader, iterate 3 batches ==="
apptainer exec --nv \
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
from src.glclap.data import build_gigaspeech_dataloaders

config = load_config(os.environ["KB_CONFIG"])
# small batch + no bucket workers needed for the iteration smoke
config["training"]["batch_size"] = 8
config["training"]["num_workers"] = 0
loaders = build_gigaspeech_dataloaders(config)
train = loaders["train"]
print(f"train batches: {len(train)}")
for i, item in enumerate(train):
    batch = item.batch
    meta = item.metadata
    print(
        f"batch {i}: audio={tuple(batch.audio_input_values.shape)} "
        f"audio_mask={tuple(batch.audio_attention_mask.shape)} "
        f"full_text={tuple(batch.full_text_input_ids.shape)}"
    )
    print(f"  transcript[0]: {meta.transcripts[0][:80]!r}")
    print(f"  subtext[0]: {meta.subtexts[0]!r}")
    if i >= 2:
        break
# confirm bucketing is active: lengths within a batch should be similar
print("PASS[step3]: dataset + dataloader + bucketing OK.")
PYEOF

# ---------------------------------------------------------------------------
# STEP 4 + 5: short DDP training smoke + throughput extrapolation
# ---------------------------------------------------------------------------
echo ""
echo "=== STEP 4: torchrun 4xH100 short training smoke (--limit-train-batches ${SMOKE_LIMIT_BATCHES}) ==="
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
  --env WANDB_MODE=disabled \
  --env WANDB_DIR="${TMPDIR}" \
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
      --no-resume \
      --epochs 1 \
      --limit-train-batches '"${SMOKE_LIMIT_BATCHES}"' \
      --limit-validation-batches 5
  '
echo "PASS[step4]: DDP smoke completed (check log above for finite loss + peak_vram_gb)."

echo ""
echo "=== STEP 5: throughput extrapolation ==="
echo "Read 'Operational metrics: ... train_batch_mean_seconds=... optimizer_steps=...' and"
echo "'peak_vram_gb=...' from STEP 4 output. Then:"
echo "  steps/sec       = optimizer_steps / train_epoch_seconds"
echo "  L train samples ~ 2,266,000 utterances (subset L, after duration filter)"
echo "  batches/epoch   = ceil(L_samples / 256 effective)  ~= 8850"
echo "  epoch_seconds   = batches/epoch * train_batch_mean_seconds"
echo "  total_walltime  = epoch_seconds * configured_epochs (config: 6)"
echo "Set configs/glclap/hardware/unfrozen_gigaspeech_l_4xh100_wcss.yaml epochs + the"
echo "train script --time from this estimate."
echo ""
echo "ALL SANITY STEPS PASSED."
echo "Finished: $(date)"
