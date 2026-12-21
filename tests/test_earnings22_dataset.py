"""Tests for the Earnings-22 dataset adapter (no HF download required)."""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf

from src.keyword_biasing.data import earnings22_dataset

try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    _HAS_PYARROW = True
except ImportError:
    pa = None
    pq = None
    _HAS_PYARROW = False

requires_pyarrow = pytest.mark.skipif(not _HAS_PYARROW, reason="pyarrow not installed")


def _fake_row(
    sid: str,
    ref: str,
    speaker: str = "spkA",
    sample_rate: int = 16000,
    duration_s: float = 0.5,
    audio_as_bytes: bool = False,
):
    n = int(sample_rate * duration_s)
    array = np.zeros(n, dtype=np.float32)
    audio_field: dict
    if audio_as_bytes:
        buf = io.BytesIO()
        sf.write(buf, array, sample_rate, format="WAV", subtype="PCM_16")
        audio_field = {"bytes": buf.getvalue(), "sampling_rate": sample_rate}
    else:
        audio_field = {"array": array, "sampling_rate": sample_rate}
    return {
        "segment_id": sid,
        "audio": audio_field,
        "transcription": ref,
        "speaker_id": speaker,
    }


def test_yield_schema_matches_run_asr_expectations() -> None:
    rows = [_fake_row("s1", "hello world", speaker="spkA")]
    out = list(earnings22_dataset.iter_earnings22_samples(dataset=rows))
    assert len(out) == 1
    sample = out[0]
    expected_keys = {
        "sample_id",
        "audio_bytes",
        "audio_sample_rate",
        "ref",
        "speaker_id",
    }
    assert expected_keys.issubset(sample.keys())
    assert sample["sample_id"] == "s1"
    assert sample["ref"] == "hello world"
    assert sample["speaker_id"] == "spkA"
    assert sample["audio_sample_rate"] == 16000
    assert isinstance(sample["audio_bytes"], bytes)
    assert len(sample["audio_bytes"]) > 0


def test_decoded_audio_bytes_roundtrip_via_soundfile() -> None:
    rows = [_fake_row("s1", "hello", duration_s=0.25)]
    out = list(earnings22_dataset.iter_earnings22_samples(dataset=rows))
    arr, sr = sf.read(io.BytesIO(out[0]["audio_bytes"]), dtype="float32")
    assert sr == 16000
    assert len(arr) == int(16000 * 0.25)


def test_filter_empty_ref() -> None:
    rows = [
        _fake_row("good", "valid transcript"),
        _fake_row("empty", ""),
        _fake_row("whitespace", "   "),
    ]
    out = list(earnings22_dataset.iter_earnings22_samples(dataset=rows))
    sids = [s["sample_id"] for s in out]
    assert sids == ["good"]


def test_sample_id_composite_unique_across_files() -> None:
    # chunked segment_id is a per-file index; the same id in two calls must not
    # collide (else resume dedup silently drops segments). file_id makes it unique.
    r1 = _fake_row("0", "first call segment")
    r1["file_id"] = "callA"
    r2 = _fake_row("0", "second call segment")
    r2["file_id"] = "callB"
    out = list(earnings22_dataset.iter_earnings22_samples(dataset=[r1, r2]))
    sids = [s["sample_id"] for s in out]
    assert sids == ["callA_0", "callB_0"]
    assert len(set(sids)) == 2


def test_filter_ignore_time_segment_in_scoring() -> None:
    rows = [
        _fake_row("real", "real content"),
        _fake_row("junk", "ignore_time_segment_in_scoring"),
        _fake_row("junk2", "IGNORE_TIME_SEGMENT_IN_SCORING"),
    ]
    out = list(earnings22_dataset.iter_earnings22_samples(dataset=rows))
    sids = [s["sample_id"] for s in out]
    assert sids == ["real"]


def test_falls_back_to_index_when_missing_id() -> None:
    rows = [
        {
            "audio": {"array": np.zeros(8000, dtype=np.float32), "sampling_rate": 16000},
            "transcription": "no id present",
        }
    ]
    out = list(earnings22_dataset.iter_earnings22_samples(dataset=rows))
    assert out[0]["sample_id"] == "earnings22_0"


def test_accepts_audio_as_bytes_dict() -> None:
    rows = [_fake_row("with_bytes", "ok", audio_as_bytes=True)]
    out = list(earnings22_dataset.iter_earnings22_samples(dataset=rows))
    assert len(out) == 1
    assert isinstance(out[0]["audio_bytes"], bytes)


def test_skips_rows_with_missing_audio() -> None:
    rows = [
        {"segment_id": "no_audio", "transcription": "text", "audio": {}},
        _fake_row("ok", "valid"),
    ]
    out = list(earnings22_dataset.iter_earnings22_samples(dataset=rows))
    assert [s["sample_id"] for s in out] == ["ok"]


def test_load_earnings22_dataset_missing_datasets_raises(monkeypatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(ImportError, match="datasets"):
        earnings22_dataset.load_earnings22_dataset()


def test_resolve_cache_dir_prefers_explicit() -> None:
    assert earnings22_dataset._resolve_cache_dir("/explicit") == "/explicit"


def test_resolve_cache_dir_uses_env(monkeypatch) -> None:
    monkeypatch.setenv("HF_DATASETS_CACHE", "/env/hf")
    assert earnings22_dataset._resolve_cache_dir(None) == "/env/hf"


# ---------------------------------------------------------------------------
# Parquet-direct loading path
# ---------------------------------------------------------------------------


def _make_audio_bytes(n_samples=1024, sr=16000):
    arr = np.zeros(n_samples, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, arr, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _write_parquet(path, rows):
    audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema(
        [
            ("file_id", pa.string()),
            ("segment_id", pa.string()),
            ("transcription", pa.string()),
            ("start_ts", pa.float64()),
            ("end_ts", pa.float64()),
            ("audio", audio_type),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path)


def _row(file_id, segment_id, transcription, start=0.0, end=1.0):
    return {
        "file_id": file_id,
        "segment_id": segment_id,
        "transcription": transcription,
        "start_ts": start,
        "end_ts": end,
        "audio": {"bytes": _make_audio_bytes(), "path": f"{segment_id}.wav"},
    }


@requires_pyarrow
def test_iter_parquet_rows_yields_row_dicts(tmp_path) -> None:
    rows = [
        _row("4341191", "seg_0", "alpha bravo"),
        _row("4341191", "seg_1", "charlie delta"),
        _row("4341191", "seg_2", "echo foxtrot"),
    ]
    _write_parquet(tmp_path / "shard.parquet", rows)

    out = list(earnings22_dataset._iter_parquet_rows(tmp_path))
    assert len(out) == 3
    expected_keys = {
        "file_id",
        "segment_id",
        "transcription",
        "start_ts",
        "end_ts",
        "audio",
    }
    for row in out:
        assert expected_keys.issubset(row.keys())
        assert isinstance(row["audio"], dict)
        assert "bytes" in row["audio"]


@requires_pyarrow
def test_iter_parquet_rows_raises_when_empty(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        list(earnings22_dataset._iter_parquet_rows(tmp_path))


@requires_pyarrow
def test_iter_parquet_rows_sorted_by_filename(tmp_path) -> None:
    _write_parquet(
        tmp_path / "0001.parquet",
        [_row("call_b", "shard1_seg0", "second shard")],
    )
    _write_parquet(
        tmp_path / "0000.parquet",
        [_row("call_a", "shard0_seg0", "first shard")],
    )

    out = list(earnings22_dataset._iter_parquet_rows(tmp_path))
    sids = [row["segment_id"] for row in out]
    assert sids == ["shard0_seg0", "shard1_seg0"]


@requires_pyarrow
def test_load_earnings22_dataset_uses_parquet_dir_when_provided(tmp_path) -> None:
    shard_dir = tmp_path / "chunked" / "test"
    shard_dir.mkdir(parents=True)
    rows = [
        _row("4341191", "p_seg_0", "alpha"),
        _row("4341191", "p_seg_1", "bravo"),
    ]
    _write_parquet(shard_dir / "0000.parquet", rows)

    result = earnings22_dataset.load_earnings22_dataset(
        parquet_dir=tmp_path, config="chunked", split="test"
    )
    # Generator, not a datasets.Dataset
    assert not hasattr(result, "__len__")
    assert hasattr(result, "__iter__")
    out = list(result)
    assert len(out) == 2
    assert [r["segment_id"] for r in out] == ["p_seg_0", "p_seg_1"]


@requires_pyarrow
def test_load_earnings22_dataset_uses_env_var(monkeypatch, tmp_path) -> None:
    shard_dir = tmp_path / "chunked" / "test"
    shard_dir.mkdir(parents=True)
    _write_parquet(
        shard_dir / "0000.parquet",
        [_row("env_call", "env_seg_0", "env-based load")],
    )
    monkeypatch.setenv("EARNINGS22_PARQUET_DIR", str(tmp_path))

    result = earnings22_dataset.load_earnings22_dataset(
        parquet_dir=None, config="chunked", split="test"
    )
    out = list(result)
    assert len(out) == 1
    assert out[0]["segment_id"] == "env_seg_0"
    assert out[0]["transcription"] == "env-based load"


def test_load_earnings22_dataset_returns_none_falls_through_to_datasets(
    monkeypatch,
) -> None:
    import sys

    monkeypatch.delenv("EARNINGS22_PARQUET_DIR", raising=False)
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(ImportError, match="datasets"):
        earnings22_dataset.load_earnings22_dataset(parquet_dir=None)


@requires_pyarrow
def test_iter_earnings22_samples_end_to_end_via_parquet(tmp_path) -> None:
    shard_dir = tmp_path / "chunked" / "test"
    shard_dir.mkdir(parents=True)
    rows = [
        _row("call_x", "valid_0", "first valid transcription"),
        _row("call_x", "valid_1", "second valid transcription"),
        _row("call_x", "empty_0", ""),
        _row("call_x", "junk_0", "ignore_time_segment_in_scoring"),
    ]
    _write_parquet(shard_dir / "0000.parquet", rows)

    out = list(
        earnings22_dataset.iter_earnings22_samples(
            parquet_dir=tmp_path, config="chunked", split="test"
        )
    )
    assert [s["sample_id"] for s in out] == ["call_x_valid_0", "call_x_valid_1"]
    for sample in out:
        arr, sr = sf.read(io.BytesIO(sample["audio_bytes"]), dtype="float32")
        assert sr == 16000
        assert len(arr) == 1024
