#!/usr/bin/env bash

#SBATCH --job-name=kb-install-pylibs-asr
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=${LOG_DIR}/kb-install-pylibs-asr_%j.out
#SBATCH --error=${LOG_DIR}/kb-install-pylibs-asr_%j.err
#SBATCH --extra=FORCE_RM_TMPDIR

# Install pylibs310-asr on an HPC cluster - tarball approach.
#
# Why a tarball?
#   - The shared storage filesystem is near the inode hard limit
#     (~999k of 1000k files used across the whole group).
#   - pip --target writes ~30k small files. That blows up the inode budget AND
#     pip's fallback path (rename -> copy on cross-device move from node-local scratch to
#     shared storage) reliably fails partway through with "Disk quota exceeded".
#   - Solution: install to node-local scratch, tar it up, ship ONE file to shared storage.
#     Downstream jobs extract to their own $TMPDIR at job start.
#
# Why en_core_web_md (not trf)?
#   - en_core_web_trf transitively pulls spacy-curated-transformers,
#     curated-tokenizers, curated-transformers, and torch>=1.12, all installed
#     via a nested pip subprocess that `spacy download` invokes WITHOUT --target.
#     That subprocess writes to /opt/conda/.../site-packages, which is read-only
#     in the apptainer container, and the whole install dies with
#     "OSError: [Errno 30] Read-only file system".
#   - en_core_web_md is a ~40 MB wheel with no torch/transformer deps; pip
#     install --target works cleanly. It provides POS tagging + NER for legacy KL pipeline components.
#   - Installing the wheel directly from the GitHub release URL via pip
#     bypasses the broken `spacy download` codepath entirely.
#
# Output:
#   ${LIBS_ROOT}/pylibs310-asr.tar.gz   (~700-900 MB)
#
# Downstream usage:
#   mkdir -p $TMPDIR/pylibs310-asr
#   tar -xzf ${LIBS_ROOT}/pylibs310-asr.tar.gz -C $TMPDIR
#   export PYTHONPATH="${LIBS_ROOT}/pylibs310:$TMPDIR/pylibs310-asr:$WORKDIR"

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
TARBALL="${LIBS_ROOT}/pylibs310-asr.tar.gz"

BUILD_DIR="${TMPDIR}/pylibs310-asr"
NLTK_DIR="${BUILD_DIR}/nltk_data"

mkdir -p "${LOG_DIR}"
mkdir -p "${PROJECT_ROOT}"

echo "Hostname: $(hostname)"
echo "Started: $(date)"
echo "TMPDIR: ${TMPDIR}"
echo "Build dir (node-local scratch): ${BUILD_DIR}"
echo "Final tarball (shared storage): ${TARBALL}"
echo ""
echo "Disk on node-local scratch at start:"
df -h "${TMPDIR}" 2>&1 || true
echo ""

export HF_HOME="${TMPDIR}/hf"
export TRANSFORMERS_CACHE="${TMPDIR}/hf"
export XDG_CACHE_HOME="${TMPDIR}/cache"
export PIP_CACHE_DIR="${TMPDIR}/pip"
mkdir -p "${HF_HOME}" "${XDG_CACHE_HOME}" "${PIP_CACHE_DIR}"

mkdir -p "${BUILD_DIR}" "${NLTK_DIR}"

export KB_BUILD_DIR="${BUILD_DIR}"
export KB_NLTK_DIR="${NLTK_DIR}"

echo ""
echo "=== Step 1: pip install to node-local scratch ==="
apptainer exec \
  -B "${BIND_MOUNT}" \
  -B "${TMPDIR}:${TMPDIR}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${LIBS_ROOT}/pylibs310:${BUILD_DIR}:${WORKDIR}" \
  --env HF_HOME="${HF_HOME}" \
  --env TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}" \
  --env XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
  --env PIP_CACHE_DIR="${PIP_CACHE_DIR}" \
  --env KB_BUILD_DIR="${KB_BUILD_DIR}" \
  --env KB_NLTK_DIR="${KB_NLTK_DIR}" \
  --env PYTHONUNBUFFERED=1 \
  "${CONTAINER}" bash -c '
    set -euo pipefail
    echo "Container python: $(which python3)"
    python3 --version

    pip install --target "${KB_BUILD_DIR}" --no-warn-script-location --upgrade \
        --timeout 600 --retries 10 \
        "nemo_toolkit[asr]==2.0.0" \
        "spacy==3.7.5" \
        "wordfreq==3.1.1" \
        "jiwer==3.0.4" \
        "faster-whisper==1.0.3" \
        "nltk==3.9.1" \
        "datasets==2.21.0"

    echo ""
    echo "=== pip install completed, installing spacy model via direct wheel ==="
    # See header comment for why we use en_core_web_md instead of trf.
    # --no-deps because spacy itself is already installed in KB_BUILD_DIR and
    # the model wheel only declares spacy>=3.7.2 as a runtime dep.
    SPACY_MD_URL="https://github.com/explosion/spacy-models/releases/download/en_core_web_md-3.7.1/en_core_web_md-3.7.1-py3-none-any.whl"
    SPACY_SM_URL="https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl"
    if ! pip install --target "${KB_BUILD_DIR}" --no-warn-script-location --no-deps \
        --timeout 600 --retries 10 "${SPACY_MD_URL}"; then
      echo "WARN: en_core_web_md install failed, falling back to en_core_web_sm" >&2
      pip install --target "${KB_BUILD_DIR}" --no-warn-script-location --no-deps \
        --timeout 600 --retries 10 "${SPACY_SM_URL}"
    fi

    echo ""
    echo "=== downloading nltk stopwords ==="
    PYTHONPATH="${KB_BUILD_DIR}:${PYTHONPATH}" python -c "import nltk; nltk.download(\"stopwords\", download_dir=\"${KB_NLTK_DIR}\")"
'

echo ""
echo "=== Step 2: inspect build dir size ==="
du -sh "${BUILD_DIR}" 2>&1
echo "File count in build:"
find "${BUILD_DIR}" -type f 2>/dev/null | wc -l

echo ""
echo "=== Step 3: tar build dir to node-local scratch ==="
TARBALL_TMP="${TMPDIR}/pylibs310-asr.tar.gz"
tar -czf "${TARBALL_TMP}" -C "${TMPDIR}" pylibs310-asr
ls -lh "${TARBALL_TMP}"

echo ""
echo "=== Step 4: copy tarball to shared storage (single file) ==="
cp -f "${TARBALL_TMP}" "${TARBALL}"
ls -lh "${TARBALL}"

echo ""
echo "=== Step 5: sanity import test (extract tarball to fresh tmp, import) ==="
TEST_DIR="${TMPDIR}/pylibs310-asr-test"
rm -rf "${TEST_DIR}"
mkdir -p "${TEST_DIR}"
tar -xzf "${TARBALL}" -C "${TEST_DIR}"
echo "extracted, contents:"
ls "${TEST_DIR}/pylibs310-asr/" | head -10

apptainer exec \
  -B "${BIND_MOUNT}" \
  -B "${TMPDIR}:${TMPDIR}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${LIBS_ROOT}/pylibs310:${TEST_DIR}/pylibs310-asr:${WORKDIR}" \
  --env PYTHONUNBUFFERED=1 \
  --env NLTK_DATA="${TEST_DIR}/pylibs310-asr/nltk_data" \
  "${CONTAINER}" python3 - <<'PYEOF'
import nemo
import spacy
import wordfreq
import jiwer
import faster_whisper
import nltk
import torch
import datasets

print("all imports OK")
print("torch version:", torch.__version__)
print("torch cuda available:", torch.cuda.is_available())
print("nemo version:", nemo.__version__)
print("spacy version:", spacy.__version__)
print("faster_whisper version:", faster_whisper.__version__)
print("wordfreq version:", wordfreq.__version__)
print("jiwer version:", jiwer.__version__)
print("nltk version:", nltk.__version__)
print("datasets version:", datasets.__version__)

# Verify spaCy model loads and the KL pipeline attributes (pos_, ent_type_) work.
for model_name in ("en_core_web_md", "en_core_web_sm"):
    try:
        nlp = spacy.load(model_name)
        doc = nlp("Barack Obama visited Berlin in March.")
        tags = [(t.text, t.pos_, t.ent_type_) for t in doc]
        print(f"spaCy model loaded: {model_name}")
        print(f"  sample tags: {tags}")
        break
    except OSError:
        continue
else:
    raise RuntimeError("No spaCy English model installed (tried md, sm).")

# Verify nltk stopwords are reachable.
from nltk.corpus import stopwords
sw = stopwords.words("english")
print(f"nltk stopwords loaded: {len(sw)} entries")
PYEOF

echo ""
echo "=== final state ==="
ls -lh "${TARBALL}"
echo "Finished: $(date)"
