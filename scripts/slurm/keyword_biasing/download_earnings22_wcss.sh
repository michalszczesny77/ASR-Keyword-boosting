#!/usr/bin/env bash

#SBATCH --job-name=kb-download-earnings22
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=${LOG_DIR}/kb-download-earnings22_%j.out
#SBATCH --error=${LOG_DIR}/kb-download-earnings22_%j.err
#SBATCH --extra=FORCE_RM_TMPDIR

# Phase 0: download Earnings-22 via the `distil-whisper/earnings22` parquet
# mirror (~119h, 25.9 GB on disk after parquet expansion).
#
# Why parquet-direct (huggingface_hub.snapshot_download)?
#   datasets==2.21.0 has a dill TypeError in its fingerprint hasher that breaks
#   the `chunked` config (DatasetGenerationError on load). We bypass `datasets`
#   entirely and pull the parquet files from the HF auto-converted
#   `refs/convert/parquet` branch. The Python adapter at
#   src/keyword_biasing/data/earnings22_dataset.py reads them directly via
#   pyarrow + soundfile, no `datasets` involvement.
#
# Why this mirror (not `revdotcom/earnings22`)?
#   The upstream `revdotcom/earnings22` repo ships a custom HF loading script
#   that references `anton-l/earnings22_baseline_5_gram@main/data/4468679.tar.gz`
#   - that auxiliary 5-gram LM repo is missing, so the script crashes before
#   any audio is downloaded. `distil-whisper/earnings22` is a parquet-only
#   conversion of the SAME 119h corpus (16 kHz mono) by the distil-whisper
#   team.
#
# Configs:
#   - chunked : 57,516 segments, max 20s each, chunked on punctuation -> ASR
#   - full    : 125 long-form recordings (whole earnings calls)
# We pull BOTH so KL extraction (long-form transcripts -> robust keyword
# stats) and ASR eval (short segments -> per-segment WER) both work.
#
# Splits: only `test` exists on this mirror (Earnings-22 is benchmark-only).
#
# Layout after download:
#   ${TARGET_DIR}/chunked/test/*.parquet
#   ${TARGET_DIR}/full/test/*.parquet
#
# Target $HOME (NFS) because shared storage is at 902/931G hard. $HOME has 827G free.
# Emits a small JSON sanity report (per-config n_shards, n_rows, total_hours).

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

TARGET_DIR="${DATA_ROOT}/earnings22/parquet"
REPORT_DIR="${OUTPUT_ROOT}/baseline_keyword_biasing"
REPORT_JSON="${REPORT_DIR}/earnings22_download_report.json"
CONTAINER="${CONTAINER_IMAGE}"

# Pylibs tarball: prefer shared storage, fall back to $HOME (storage policy in flux)
if [ -f "${LIBS_ROOT}/pylibs310-asr.tar.gz" ]; then
  PYLIBS_TARBALL="${LIBS_ROOT}/pylibs310-asr.tar.gz"
elif [ -f "${HOME}/pylibs310-asr.tar.gz" ]; then
  PYLIBS_TARBALL="${HOME}/pylibs310-asr.tar.gz"
else
  echo "ERROR: pylibs310-asr.tar.gz not found under LIBS_ROOT or HOME" >&2
  exit 1
fi
PYLIBS_ASR_DIR="${TMPDIR}/pylibs310-asr"

mkdir -p "${TARGET_DIR}" "${REPORT_DIR}" "${LOG_DIR}"

echo "Hostname: $(hostname)"
echo "Started:  $(date)"
echo "Target:   ${TARGET_DIR}"
echo "Report:   ${REPORT_JSON}"
df -h "${HOME}" | tail -2

echo ""
echo "=== Extracting pylibs310-asr tarball to ${TMPDIR} ==="
tar -xzf "${PYLIBS_TARBALL}" -C "${TMPDIR}"

# HF cache env (snapshot_download doesn't strictly need these, but keep them
# consistent so HF infra retries / token resolution behave the same as in
# other jobs).
export HF_HOME="${TARGET_DIR}/_hf"
export HF_DATASETS_CACHE="${TARGET_DIR}/_hf/datasets"
export HF_HUB_CACHE="${TARGET_DIR}/_hf/hub"
export HF_HUB_ENABLE_HF_TRANSFER=0
export XDG_CACHE_HOME="${TMPDIR}/cache"
mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}" "${HF_HUB_CACHE}" "${XDG_CACHE_HOME}"

apptainer exec \
  -B "${BIND_MOUNT}" \
  -B "${HOME}:${HOME}" \
  -B "${TMPDIR}:${TMPDIR}" \
  --env PYTHONNOUSERSITE=1 \
  --env PYTHONPATH="${LIBS_ROOT}/pylibs310:${PYLIBS_ASR_DIR}" \
  --env HF_HOME="${HF_HOME}" \
  --env HF_DATASETS_CACHE="${HF_DATASETS_CACHE}" \
  --env HF_HUB_CACHE="${HF_HUB_CACHE}" \
  --env HF_HUB_ENABLE_HF_TRANSFER=0 \
  --env XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
  --env PYTHONUNBUFFERED=1 \
  --env TARGET_DIR="${TARGET_DIR}" \
  --env REPORT_JSON="${REPORT_JSON}" \
  "${CONTAINER}" python3 - <<'PYEOF'
import glob
import json
import os
import time

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

target = os.environ["TARGET_DIR"]
report_json = os.environ["REPORT_JSON"]

HF_REPO = "distil-whisper/earnings22"
REVISION = "refs/convert/parquet"
SPLIT = "test"
CONFIGS = ("chunked", "full")

report = {
    "target_dir": target,
    "hf_repo": HF_REPO,
    "revision": REVISION,
    "split": SPLIT,
    "configs": {},
}

for config in CONFIGS:
    print(f"\n=== snapshot_download config={config} split={SPLIT} ===", flush=True)
    t0 = time.time()
    try:
        snapshot_download(
            repo_id=HF_REPO,
            repo_type="dataset",
            revision=REVISION,
            allow_patterns=[f"{config}/{SPLIT}/*.parquet"],
            local_dir=target,
            local_dir_use_symlinks=False,
            max_workers=4,
        )
    except Exception as e:
        print(f"FAILED config={config}: {type(e).__name__}: {e}", flush=True)
        report["configs"][config] = {"error": f"{type(e).__name__}: {e}"}
        continue

    shard_dir = os.path.join(target, config, SPLIT)
    files = sorted(glob.glob(os.path.join(shard_dir, "*.parquet")))
    n_shards = len(files)

    n_rows = 0
    total_hours = None
    total_hours_source = None
    sample_id_first = None
    sample_id_last = None

    if not files:
        print(f"  WARNING: no parquet files under {shard_dir}", flush=True)
        report["configs"][config] = {
            "shard_dir": shard_dir,
            "n_shards": 0,
            "n_rows": 0,
            "total_hours": None,
            "elapsed_s": round(time.time() - t0, 1),
            "error": "no parquet files found",
        }
        continue

    # Per-file metadata pass: cheap (header-only); collect row count + try to
    # compute total_hours from a duration-bearing column without touching audio.
    total_seconds = 0.0
    duration_col = None
    schema = None
    for path in files:
        pf = pq.ParquetFile(path)
        n_rows += pf.metadata.num_rows
        if schema is None:
            schema = pf.schema_arrow

    # Find a duration-bearing column to sum (chunked has start_ts/end_ts,
    # full has file_length). Fall back to "duration" / "duration_s" if either
    # mirror revision changes naming.
    col_names = [f.name for f in schema] if schema is not None else []
    if "end_ts" in col_names and "start_ts" in col_names:
        duration_col = "end_ts-start_ts"
        try:
            for path in files:
                tbl = pq.read_table(path, columns=["start_ts", "end_ts"])
                starts = tbl.column("start_ts").to_pylist()
                ends = tbl.column("end_ts").to_pylist()
                total_seconds += sum(
                    float(e) - float(s) for s, e in zip(starts, ends)
                )
            total_hours = round(total_seconds / 3600.0, 3)
            total_hours_source = "end_ts-start_ts"
        except Exception as e:
            print(f"  chunked-duration compute failed: {e}", flush=True)
    else:
        for cand in ("file_length", "duration", "duration_s", "audio_duration", "length"):
            if cand in col_names:
                duration_col = cand
                break
        if duration_col is not None:
            try:
                for path in files:
                    tbl = pq.read_table(path, columns=[duration_col])
                    total_seconds += sum(
                        float(v) for v in tbl.column(duration_col).to_pylist() if v is not None
                    )
                total_hours = round(total_seconds / 3600.0, 3)
                total_hours_source = f"column:{duration_col}"
            except Exception as e:
                print(f"  duration column sum failed: {e}", flush=True)

    if total_hours is None:
        print(
            "  total_hours unavailable (no recognized duration column); proceeding",
            flush=True,
        )

    # Sample IDs: take the first row of first file + last row of last file
    # if a likely id column is present.
    id_col = next(
        (c for c in ("segment_id", "id", "audio_id", "file") if c in col_names),
        None,
    )
    if id_col is not None:
        try:
            first_tbl = pq.read_table(files[0], columns=[id_col])
            last_tbl = pq.read_table(files[-1], columns=[id_col])
            first_vals = first_tbl.column(id_col).to_pylist()
            last_vals = last_tbl.column(id_col).to_pylist()
            if first_vals:
                sample_id_first = str(first_vals[0])
            if last_vals:
                sample_id_last = str(last_vals[-1])
        except Exception as e:
            print(f"  id column sample failed: {e}", flush=True)

    elapsed = time.time() - t0
    report["configs"][config] = {
        "shard_dir": shard_dir,
        "n_shards": n_shards,
        "n_rows": n_rows,
        "total_hours": total_hours,
        "total_hours_source": total_hours_source,
        "duration_col": duration_col,
        "id_col": id_col,
        "sample_id_first": sample_id_first,
        "sample_id_last": sample_id_last,
        "columns": col_names,
        "elapsed_s": round(elapsed, 1),
    }
    print(
        f"config={config} shards={n_shards} rows={n_rows} "
        f"total_hours={total_hours} took {elapsed:.1f}s",
        flush=True,
    )

os.makedirs(os.path.dirname(report_json), exist_ok=True)
with open(report_json, "w") as fh:
    json.dump(report, fh, indent=2)
print(f"\nWrote report: {report_json}", flush=True)
PYEOF

echo ""
echo "=== final layout ==="
ls -la "${TARGET_DIR}" | head -30
for cfg in chunked full; do
  if [ -d "${TARGET_DIR}/${cfg}/test" ]; then
    echo "--- ${cfg}/test ---"
    ls -la "${TARGET_DIR}/${cfg}/test" | head -10
  fi
done
du -sh "${TARGET_DIR}" 2>&1

echo ""
echo "=== home space ==="
df -h "${HOME}" | tail -2

echo ""
echo "Finished: $(date)"
