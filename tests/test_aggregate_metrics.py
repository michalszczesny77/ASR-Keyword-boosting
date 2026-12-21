"""Tests for ASR JSONL aggregation + paired comparisons."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from src.keyword_biasing.inference import aggregate_metrics as agg

JIWER_AVAILABLE = importlib.util.find_spec("jiwer") is not None


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def test_load_jsonl_parses_lines(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    _write_jsonl(
        p,
        [
            {"sample_id": "a", "ref": "hi", "hyp": "hi"},
            {"sample_id": "b", "ref": "yo", "hyp": "yo"},
        ],
    )
    out = agg.load_jsonl(p)
    assert len(out) == 2
    assert out[0]["sample_id"] == "a"
    assert out[1]["sample_id"] == "b"


def test_load_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    p.write_text('{"sample_id": "a"}\n\n  \n{"sample_id": "b"}\n', encoding="utf-8")
    out = agg.load_jsonl(p)
    assert [r["sample_id"] for r in out] == ["a", "b"]


def test_duration_bucket_edges() -> None:
    assert agg._duration_bucket(None) == "unknown"
    assert agg._duration_bucket(4.9) == "short_lt_5s"
    assert agg._duration_bucket(5.0) == "medium_5_to_10s"
    assert agg._duration_bucket(10.0) == "medium_5_to_10s"
    assert agg._duration_bucket(10.01) == "long_gt_10s"


def test_index_by_sample_id_drops_missing() -> None:
    rows = [
        {"sample_id": "a", "wer": 0.0},
        {"sample_id": None, "wer": 0.1},
        {"sample_id": "b", "wer": 0.2},
    ]
    idx = agg._index_by_sample_id(rows)
    assert set(idx) == {"a", "b"}


def test_discover_jsonl_handles_model_with_underscore(tmp_path: Path) -> None:
    (tmp_path / "asr_whisper_large_v3_no_prompt.jsonl").touch()
    (tmp_path / "asr_parakeet_glclap.jsonl").touch()
    (tmp_path / "asr_whisper_large_v3_oracle.jsonl").touch()
    out = agg._discover_jsonl(tmp_path)
    keys = set(out.keys())
    assert ("whisper_large_v3", "no_prompt") in keys
    assert ("whisper_large_v3", "oracle") in keys
    assert ("parakeet", "glclap") in keys


def test_discover_jsonl_falls_back_to_rsplit_for_unknown_config(tmp_path: Path) -> None:
    (tmp_path / "asr_foo_customcfg.jsonl").touch()
    out = agg._discover_jsonl(tmp_path)
    assert ("foo", "customcfg") in out


def test_load_keyword_lemmas_supports_string_list(tmp_path: Path) -> None:
    p = tmp_path / "kw.json"
    p.write_text(json.dumps(["Foo", "bar", "baz"]), encoding="utf-8")
    out = agg._load_keyword_lemmas(p)
    assert out == {"foo", "bar", "baz"}


def test_load_keyword_lemmas_supports_dict_list(tmp_path: Path) -> None:
    p = tmp_path / "kw.json"
    p.write_text(
        json.dumps([{"lemma": "patient", "surface_top": "patients"}, {"surface_top": "Climate"}]),
        encoding="utf-8",
    )
    out = agg._load_keyword_lemmas(p)
    assert out == {"patient", "climate"}


def test_load_keyword_lemmas_supports_wrapped_dict(tmp_path: Path) -> None:
    p = tmp_path / "kw.json"
    p.write_text(json.dumps({"keywords": [{"lemma": "X"}, {"lemma": "Y"}]}), encoding="utf-8")
    out = agg._load_keyword_lemmas(p)
    assert out == {"x", "y"}


def test_finite_values_drops_inf_nan() -> None:
    out = agg._finite_values([0.1, float("inf"), float("nan"), 0.2, None])
    assert out == [0.1, 0.2]


def test_summarize_metric_empty_returns_zeros() -> None:
    out = agg._summarize_metric([], n_iter=10, seed=42)
    assert out == {"value": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "n_samples": 0}


@pytest.mark.skipif(not JIWER_AVAILABLE, reason="jiwer not installed")
def test_aggregate_run_metrics_hand_crafted(tmp_path: Path) -> None:
    p = tmp_path / "asr_whisper_oracle.jsonl"
    _write_jsonl(
        p,
        [
            {
                "sample_id": "s1",
                "duration_s": 4.0,
                "ref": "the patient took medicine",
                "hyp": "the patient took medicine",
            },
            {
                "sample_id": "s2",
                "duration_s": 7.0,
                "ref": "the patient took medicine",
                "hyp": "the patient took aspirin",
            },
            {
                "sample_id": "s3",
                "duration_s": 12.0,
                "ref": "the patient took medicine",
                "hyp": "the patient took the medicine",
            },
        ],
    )
    out = agg.aggregate_run_metrics(p, keywords_lemmas={"patient", "medicine"}, n_iter=200, seed=42)
    assert out["n_samples_total"] == 3
    assert 0.0 < out["metrics"]["wer"]["value"] < 1.0
    assert out["metrics"]["wer"]["n_samples"] == 3
    assert out["metrics"]["recall_kw"]["value"] > 0.0


@pytest.mark.skipif(not JIWER_AVAILABLE, reason="jiwer not installed")
def test_aggregate_diagnostics_buckets(tmp_path: Path) -> None:
    p = tmp_path / "asr_x_no_prompt.jsonl"
    _write_jsonl(
        p,
        [
            {"sample_id": "s1", "duration_s": 3.0, "ref": "the patient", "hyp": "the patient"},
            {"sample_id": "s2", "duration_s": 7.0, "ref": "hello world", "hyp": "hello world"},
            {"sample_id": "s3", "duration_s": 15.0, "ref": "patient zero", "hyp": "patient zero"},
            {
                "sample_id": "s4",
                "duration_s": 11.0,
                "ref": "just chatter here",
                "hyp": "just chatter here",
            },
        ],
    )
    out = agg.aggregate_diagnostics(p, keywords_lemmas={"patient"}, n_iter=100, seed=42)
    kw_bucket = out["keyword_bucket_wer"]
    assert kw_bucket["with_keyword"]["n_samples"] == 2
    assert kw_bucket["without_keyword"]["n_samples"] == 2
    dur = out["duration_bucket_wer"]
    assert dur["short_lt_5s"]["n_samples"] == 1
    assert dur["medium_5_to_10s"]["n_samples"] == 1
    assert dur["long_gt_10s"]["n_samples"] == 2


@pytest.mark.skipif(not JIWER_AVAILABLE, reason="jiwer not installed")
def test_paired_comparison_identical_runs_p_one(tmp_path: Path) -> None:
    records = [
        {"sample_id": "a", "ref": "hello world", "hyp": "hello world"},
        {"sample_id": "b", "ref": "the patient", "hyp": "the patient"},
        {"sample_id": "c", "ref": "good morning", "hyp": "good morning"},
    ]
    pa = tmp_path / "a.jsonl"
    pb = tmp_path / "b.jsonl"
    _write_jsonl(pa, records)
    _write_jsonl(pb, records)
    out = agg.paired_comparison(pa, pb, keywords_lemmas={"patient"}, n_iter=200, seed=42)
    assert out["n_paired"] == 3
    assert abs(out["delta_mean"]) < 1e-9
    assert out["p_value"] == 1.0


@pytest.mark.skipif(not JIWER_AVAILABLE, reason="jiwer not installed")
def test_paired_comparison_clearly_worse_run_is_significant(tmp_path: Path) -> None:
    good_records = []
    bad_records = []
    for i in range(50):
        good_records.append(
            {
                "sample_id": f"s{i}",
                "ref": "the patient took medicine",
                "hyp": "the patient took medicine",
            }
        )
        bad_records.append(
            {
                "sample_id": f"s{i}",
                "ref": "the patient took medicine",
                "hyp": "the dog ran fast today",
            }
        )
    pa = tmp_path / "good.jsonl"
    pb = tmp_path / "bad.jsonl"
    _write_jsonl(pa, good_records)
    _write_jsonl(pb, bad_records)
    out = agg.paired_comparison(
        pa, pb, keywords_lemmas={"patient", "medicine"}, n_iter=500, seed=42
    )
    assert out["delta_mean"] > 0.5
    assert out["p_value"] < 0.05


@pytest.mark.skipif(not JIWER_AVAILABLE, reason="jiwer not installed")
def test_paired_comparison_deterministic_with_seed(tmp_path: Path) -> None:
    records = [
        {"sample_id": f"s{i}", "ref": "foo bar baz", "hyp": "foo bar qux"} for i in range(20)
    ]
    pa = tmp_path / "a.jsonl"
    pb = tmp_path / "b.jsonl"
    _write_jsonl(pa, records)
    _write_jsonl(
        pb, [{"sample_id": r["sample_id"], "ref": r["ref"], "hyp": "foo bar baz"} for r in records]
    )
    a = agg.paired_comparison(pa, pb, keywords_lemmas={"foo"}, n_iter=300, seed=42)
    b = agg.paired_comparison(pa, pb, keywords_lemmas={"foo"}, n_iter=300, seed=42)
    assert a == b


def test_paired_comparison_unknown_metric_raises(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    _write_jsonl(p, [{"sample_id": "a", "ref": "hi", "hyp": "hi"}])
    with pytest.raises(ValueError, match="unknown metric"):
        agg.paired_comparison(p, p, keywords_lemmas=set(), metric="bogus")


@pytest.mark.skipif(not JIWER_AVAILABLE, reason="jiwer not installed")
def test_run_full_aggregation_end_to_end(tmp_path: Path) -> None:
    kw_path = tmp_path / "kw.json"
    kw_path.write_text(json.dumps(["patient", "medicine"]), encoding="utf-8")

    common_refs = [
        {"sample_id": "s1", "duration_s": 4.0, "ref": "the patient took medicine"},
        {"sample_id": "s2", "duration_s": 7.5, "ref": "the patient took medicine"},
        {"sample_id": "s3", "duration_s": 12.0, "ref": "no keywords here today"},
    ]
    no_prompt = [
        {**r, "hyp": "the patient took aspirin"}
        if r["sample_id"] != "s3"
        else {**r, "hyp": r["ref"]}
        for r in common_refs
    ]
    oracle = [{**r, "hyp": r["ref"]} for r in common_refs]

    paths = {
        ("whisper", "no_prompt"): tmp_path / "asr_whisper_no_prompt.jsonl",
        ("whisper", "oracle"): tmp_path / "asr_whisper_oracle.jsonl",
    }
    _write_jsonl(paths[("whisper", "no_prompt")], no_prompt)
    _write_jsonl(paths[("whisper", "oracle")], oracle)

    out_path = tmp_path / "metrics.json"
    payload = agg.run_full_aggregation(
        jsonl_paths=paths,
        keywords_json=kw_path,
        output_json=out_path,
        n_iter=200,
        seed=42,
    )
    assert out_path.exists()
    assert "whisper|no_prompt" in payload["runs"]
    assert "whisper|oracle" in payload["runs"]
    cmps = payload["paired_comparisons"]
    oracle_vs_baseline = [
        c
        for c in cmps
        if c["config_a"] == "no_prompt" and c["config_b"] == "oracle" and c["metric"] == "wer"
    ]
    assert len(oracle_vs_baseline) == 1
    assert oracle_vs_baseline[0]["delta_mean"] < 0.0
