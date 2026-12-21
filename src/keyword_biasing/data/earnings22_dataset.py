"""Earnings-22 dataset adapter for run_asr.py.

Loads `distil-whisper/earnings22` (~119h financial earnings calls, multi-accent)
and yields dicts with the same schema as iter_tedlium_samples:
    {sample_id, audio_bytes, audio_sample_rate, ref, speaker_id}

Two load paths:

1. `parquet_dir` (preferred, pre-downloaded parquet files)
   Read pre-downloaded parquet shards directly via pyarrow, bypassing
   `datasets.load_dataset`. The HF `datasets==2.21.0` library has a dill
   pickling bug in its fingerprinting code path (`Hasher.hash` on the
   chunked config's large `data_files` dict TypeErrors with newer
   stdlib pickle), so the parquet bypass is the only reliable route.
   Download via `huggingface_hub.snapshot_download(revision="refs/convert/parquet")`.

2. `datasets.load_dataset` fallback (tests / single-file inspection)
   Still supported when `parquet_dir` is None and a sequence-like dataset
   isn't injected. Works for the `full` config; fails for `chunked` on
   due to the dill bug above.

The `distil-whisper/earnings22` parquet schema (refs/convert/parquet branch):
    file_id:       string  (call identifier, e.g. "4341191")
    segment_id:    string  (per-segment id, chunked config only)
    transcription: string
    start_ts:      float   (chunked config only)
    end_ts:        float
    audio: struct<bytes: binary, path: string>
Both bytes and path are populated; `bytes` holds the encoded mp3/flac
container directly, so soundfile.read(io.BytesIO(bytes)) decodes without
re-encoding (saves CPU + memory vs the legacy datasets path that decodes
to float32 numpy arrays).
"""

from __future__ import annotations

import glob
import io
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

DEFAULT_HF_PATH = "distil-whisper/earnings22"
DEFAULT_CONFIG = "chunked"
DEFAULT_SPLIT = "test"
JUNK_REFS = {"", "ignore_time_segment_in_scoring"}


def _resolve_cache_dir(cache_dir: str | Path | None) -> str | None:
    if cache_dir:
        return str(cache_dir)
    for env_key in ("HF_DATASETS_CACHE", "HF_HOME", "TMPDIR"):
        env_val = os.environ.get(env_key)
        if env_val:
            return env_val
    return None


def _resolve_parquet_dir(
    parquet_dir: str | Path | None,
    config: str | None,
    split: str,
) -> Path | None:
    """Resolve the on-disk parquet directory holding the shard files.

    Search order:
      1. explicit `parquet_dir` arg
      2. EARNINGS22_PARQUET_DIR env var
    Both should point at the root that contains `<config>/<split>/*.parquet`
    (the layout produced by `snapshot_download(revision="refs/convert/parquet")`).
    Returns the resolved per-(config,split) directory if it exists, else None.
    """
    base = parquet_dir or os.environ.get("EARNINGS22_PARQUET_DIR")
    if not base:
        return None
    base_path = Path(base)
    candidate = base_path
    if config:
        candidate = candidate / config
    candidate = candidate / split
    if candidate.is_dir() and any(candidate.glob("*.parquet")):
        return candidate
    return None


def _array_to_wav_bytes(array: Any, sample_rate: int) -> bytes:
    import numpy as np
    import soundfile as sf

    if array is None:
        return b""
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32, copy=False)
    buf = io.BytesIO()
    sf.write(buf, arr, int(sample_rate), format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _normalize_earnings22_row(row: dict, index: int) -> dict:
    file_id = row.get("file_id")
    base_id = row.get("segment_id") or row.get("id") or row.get("utterance_id") or row.get("file")
    # segment_id in the chunked config is a PER-FILE index (e.g. "0","1",...), so
    # it collides across the 125 calls. Compose with file_id for a globally-unique
    # sample_id - required for resume dedup (collect_processed_ids) to be correct.
    if file_id is not None and base_id is not None:
        sample_id = f"{file_id}_{base_id}"
    elif base_id is not None:
        sample_id = str(base_id)
    elif file_id is not None:
        sample_id = f"{file_id}_{index}"
    else:
        sample_id = f"earnings22_{index}"
    audio = row.get("audio") or {}
    if isinstance(audio, dict):
        array = audio.get("array")
        sample_rate = audio.get("sampling_rate") or row.get("sampling_rate") or 16000
        audio_bytes = audio.get("bytes")
        if audio_bytes is None and array is not None:
            audio_bytes = _array_to_wav_bytes(array, int(sample_rate))
    elif isinstance(audio, (bytes, bytearray)):
        audio_bytes = bytes(audio)
        sample_rate = row.get("sampling_rate") or 16000
    else:
        audio_bytes = None
        sample_rate = row.get("sampling_rate") or 16000

    ref = (
        row.get("transcription")
        or row.get("transcript")
        or row.get("text")
        or row.get("sentence")
        or row.get("ref")
        or ""
    )
    speaker_id = row.get("speaker_id") or row.get("speaker") or row.get("file") or ""
    return {
        "sample_id": str(sample_id),
        "audio_bytes": audio_bytes,
        "audio_sample_rate": int(sample_rate) if sample_rate else None,
        "ref": str(ref),
        "speaker_id": str(speaker_id),
    }


def _is_junk_ref(ref: str) -> bool:
    if ref is None:
        return True
    return ref.strip().lower() in JUNK_REFS


def _iter_parquet_rows(parquet_dir: Path, batch_size: int = 64) -> Iterator[dict]:
    """Yield raw row dicts from all *.parquet files under `parquet_dir`.

    Sorted by filename so iteration order is deterministic across runs.
    Streams via `iter_batches` so memory stays bounded regardless of shard size.
    """
    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(parquet_dir / "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no *.parquet files under {parquet_dir}")
    for fp in files:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=batch_size):
            yield from batch.to_pylist()


def load_earnings22_dataset(
    hf_path: str = DEFAULT_HF_PATH,
    split: str = DEFAULT_SPLIT,
    cache_dir: str | Path | None = None,
    config: str | None = DEFAULT_CONFIG,
    parquet_dir: str | Path | None = None,
) -> Any:
    """Return an iterable of row dicts for downstream normalization.

    Prefers parquet-direct loading when `parquet_dir` (or EARNINGS22_PARQUET_DIR
    env) resolves to a directory containing shard files. Falls back to
    `datasets.load_dataset` otherwise.
    """
    resolved_parquet = _resolve_parquet_dir(parquet_dir, config, split)
    if resolved_parquet is not None:
        return _iter_parquet_rows(resolved_parquet)

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Earnings-22 loader requires either `parquet_dir` pointing at "
            "snapshot_download output OR `datasets` installed. Install via "
            "requirements_keyword_biasing.txt."
        ) from exc

    resolved_cache = _resolve_cache_dir(cache_dir)
    if config:
        return load_dataset(hf_path, name=config, split=split, cache_dir=resolved_cache)
    return load_dataset(hf_path, split=split, cache_dir=resolved_cache)


def iter_earnings22_samples(
    hf_path: str = DEFAULT_HF_PATH,
    split: str = DEFAULT_SPLIT,
    cache_dir: str | Path | None = None,
    dataset: Any = None,
    config: str | None = DEFAULT_CONFIG,
    parquet_dir: str | Path | None = None,
) -> Iterator[dict]:
    """Yield dicts matching iter_tedlium_samples' schema.

    `dataset` lets tests inject a sequence-like fixture (list of dicts).
    When None, we delegate to load_earnings22_dataset (parquet-first, datasets fallback).
    """
    ds = (
        dataset
        if dataset is not None
        else load_earnings22_dataset(
            hf_path=hf_path,
            split=split,
            cache_dir=cache_dir,
            config=config,
            parquet_dir=parquet_dir,
        )
    )
    skipped = 0
    for index, row in enumerate(ds):
        normalized = _normalize_earnings22_row(dict(row), index)
        if _is_junk_ref(normalized["ref"]):
            skipped += 1
            continue
        if not normalized["audio_bytes"]:
            skipped += 1
            continue
        yield normalized
    if skipped:
        print(f"iter_earnings22_samples: skipped {skipped} rows (junk ref or missing audio)")
