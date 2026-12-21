"""Unit tests for Phase 1 mini-experiment (top-K vs threshold sweep)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from src.keyword_biasing.inference import mini_experiment as me


def test_clean_text_strips_markers() -> None:
    assert me._clean_text("Hello <unk> WORLD (( noise ))") == "hello world"


def test_stratify_indices_balanced_buckets() -> None:
    oracle_counts = [0] * 100 + [1] * 100 + [3] * 100
    picks = me._stratify_indices(oracle_counts, n_samples=30, seed=42)
    assert len(picks) == 30
    n_zero = sum(1 for i in picks if oracle_counts[i] == 0)
    n_one = sum(1 for i in picks if oracle_counts[i] == 1)
    n_many = sum(1 for i in picks if oracle_counts[i] >= 2)
    assert n_zero == 10
    assert n_one == 10
    assert n_many == 10


def test_stratify_indices_short_bucket_falls_back() -> None:
    oracle_counts = [0] * 2 + [1] * 100 + [3] * 100
    picks = me._stratify_indices(oracle_counts, n_samples=60, seed=42)
    assert len(picks) == 60


def test_stratify_indices_deterministic_with_seed() -> None:
    counts = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]
    a = me._stratify_indices(counts, n_samples=6, seed=42)
    b = me._stratify_indices(counts, n_samples=6, seed=42)
    assert a == b


def test_per_sample_metrics_perfect_match() -> None:
    recall, precision, f1 = me._per_sample_metrics({"a", "b"}, {"a", "b"})
    assert recall == 1.0
    assert precision == 1.0
    assert f1 == 1.0


def test_per_sample_metrics_partial_match() -> None:
    recall, precision, f1 = me._per_sample_metrics({"a", "b", "c"}, {"a", "b"})
    assert recall == 1.0
    assert precision == pytest.approx(2 / 3)
    assert f1 == pytest.approx(2 * (2 / 3) * 1.0 / ((2 / 3) + 1.0))


def test_per_sample_metrics_oracle_empty_returns_nan_recall() -> None:
    recall, _precision, f1 = me._per_sample_metrics({"a"}, set())
    assert math.isnan(recall)
    assert math.isnan(f1)


def test_per_sample_metrics_retrieved_empty_is_precision_one() -> None:
    recall, precision, f1 = me._per_sample_metrics(set(), {"a", "b"})
    assert recall == 0.0
    assert precision == 1.0
    assert f1 == 0.0


def test_safe_f1_zero_both() -> None:
    assert me._safe_f1(0.0, 0.0) == 0.0


def test_aggregate_skips_nan() -> None:
    assert me._aggregate([1.0, math.nan, 0.0]) == 0.5
    assert math.isnan(me._aggregate([math.nan, math.nan]))


def test_select_top_k_returns_correct_subset() -> None:
    scores = torch.tensor([0.9, 0.1, 0.5, 0.7, 0.3])
    lemmas = ["a", "b", "c", "d", "e"]
    out = me._select_top_k(scores, lemmas, k=2)
    assert out == {"a", "d"}


def test_select_top_k_zero_returns_empty() -> None:
    scores = torch.tensor([0.9, 0.1])
    assert me._select_top_k(scores, ["a", "b"], k=0) == set()


def test_select_top_k_larger_than_n_returns_all() -> None:
    scores = torch.tensor([0.9, 0.1])
    out = me._select_top_k(scores, ["a", "b"], k=10)
    assert out == {"a", "b"}


def test_select_threshold_returns_above_threshold() -> None:
    scores = torch.tensor([0.9, 0.1, 0.5])
    lemmas = ["a", "b", "c"]
    out = me._select_threshold(scores, lemmas, threshold=0.4)
    assert out == {"a", "c"}


def test_select_threshold_strict_zero_returns_none() -> None:
    scores = torch.tensor([0.1, 0.2])
    out = me._select_threshold(scores, ["a", "b"], threshold=0.9)
    assert out == set()


def test_select_keyword_subset_caps_count() -> None:
    keywords = [{"lemma": f"k{i}", "score": float(i)} for i in range(10)]
    subset = me._select_keyword_subset(keywords, max_n=3)
    assert len(subset) == 3
    assert {k["lemma"] for k in subset} == {"k9", "k8", "k7"}


def test_select_keyword_subset_no_cap_returns_all() -> None:
    keywords = [{"lemma": "a", "score": 1.0}, {"lemma": "b", "score": 2.0}]
    assert me._select_keyword_subset(keywords, max_n=0) is not keywords
    assert len(me._select_keyword_subset(keywords, max_n=0)) == 2


def test_parse_csv_helpers() -> None:
    assert me._parse_csv_ints("1, 2 ,3") == [1, 2, 3]
    assert me._parse_csv_floats("0.1, 0.5") == [0.1, 0.5]


def test_build_arg_parser_required() -> None:
    parser = me.build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_build_arg_parser_minimal() -> None:
    parser = me.build_arg_parser()
    args = parser.parse_args(
        [
            "--checkpoint",
            "ckpt.pt",
            "--keywords",
            "kw.json",
            "--tedlium-dir",
            "/tmp/ted",
            "--output",
            "out.json",
        ]
    )
    assert args.n_samples == 500
    assert args.top_k == "5,10,20,50"
    assert args.seed == 42
    assert args.keyword_subset_size == 1000


class _FakeGLCLAPModel:
    """Minimal stub for GLCLAPModel.encode_audio."""

    def __init__(self, pooled_per_sample: torch.Tensor) -> None:
        self._pooled = pooled_per_sample
        self._call_idx = 0

    def encode_audio(self, *, audio_input_values, audio_attention_mask):
        pooled = self._pooled[self._call_idx].unsqueeze(0)
        self._call_idx += 1
        # Local (frame-level) head: expose a single frame == the pooled vector so
        # max-over-frames reduces to the pooled cosine the tests assert on.
        frames = pooled.unsqueeze(1)  # [B=1, T=1, D]
        return frames, pooled, None


def test_run_sweep_with_mocked_glclap() -> None:
    keyword_lemmas = ["a", "b", "c"]
    keyword_embeddings = torch.eye(3)

    samples = [
        {
            "sample_id": "s0",
            "audio_array": [0.0],
            "sample_rate": 16000,
            "ref_text": "",
            "oracle_kw_lemmas": ["a"],
        },
        {
            "sample_id": "s1",
            "audio_array": [0.0],
            "sample_rate": 16000,
            "ref_text": "",
            "oracle_kw_lemmas": ["b"],
        },
        {
            "sample_id": "s2",
            "audio_array": [0.0],
            "sample_rate": 16000,
            "ref_text": "",
            "oracle_kw_lemmas": [],
        },
    ]

    pooled = torch.stack(
        [
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([0.0, 1.0, 0.0]),
            torch.tensor([0.0, 0.0, 1.0]),
        ]
    )
    model = _FakeGLCLAPModel(pooled)
    keywords = [{"lemma": lem} for lem in keyword_lemmas]

    result = me.run_sweep(
        samples=samples,
        glclap_model=model,
        keywords=keywords,
        keyword_embeddings=keyword_embeddings,
        top_k_values=[1, 2],
        threshold_values=[0.5],
        device="cpu",
    )

    assert result["n_samples"] == 3
    assert result["n_keywords"] == 3

    by_key = {(s["mode"], s["value"]): s for s in result["settings"]}

    top1 = by_key[("top_k", 1)]
    assert top1["recall"] == 1.0
    assert top1["precision"] == 1.0
    assert top1["f1"] == 1.0
    assert top1["n_samples_zero_kw"] == 1
    assert top1["n_samples_with_kw"] == 2

    top2 = by_key[("top_k", 2)]
    assert top2["recall"] == 1.0
    assert top2["precision"] == 0.5

    thresh = by_key[("threshold", 0.5)]
    assert thresh["recall"] == 1.0
    assert thresh["precision"] == 1.0


def test_compute_audio_similarity_uses_device_embeddings() -> None:
    pooled = torch.tensor([[1.0, 0.0, 0.0]])
    model = _FakeGLCLAPModel(pooled)
    keyword_embeddings_device = torch.eye(3)
    sample = {
        "audio_array": [0.0, 0.0, 0.0],
        "sample_rate": 16000,
    }
    sim = me._compute_audio_similarity(
        sample=sample,
        glclap_model=model,
        keyword_embeddings_device=keyword_embeddings_device,
        device="cpu",
    )
    assert sim.tolist() == [1.0, 0.0, 0.0]


def test_cli_calls_pipeline_with_mocks(tmp_path) -> None:
    import json

    keywords_payload = {
        "keywords": [
            {"lemma": "a", "surface_top": "a", "score": 1.0},
            {"lemma": "b", "surface_top": "b", "score": 0.5},
        ]
    }
    keywords_file = tmp_path / "keywords.json"
    keywords_file.write_text(json.dumps(keywords_payload))

    fake_samples = [
        {
            "sample_id": "s0",
            "audio_array": [0.0],
            "sample_rate": 16000,
            "ref_text": "",
            "oracle_kw_lemmas": ["a"],
        }
    ]
    keyword_emb = torch.eye(2)
    pooled = torch.tensor([[1.0, 0.0]])

    fake_model = _FakeGLCLAPModel(pooled)

    output_path = tmp_path / "out.json"

    with (
        patch.object(me, "_load_glclap", return_value=(fake_model, {})),
        patch.object(me, "stratified_sample", return_value=fake_samples),
        patch(
            "src.keyword_biasing.inference.retrieval.compute_keyword_embeddings",
            return_value=keyword_emb,
        ),
        patch("transformers.BertTokenizer.from_pretrained", return_value=SimpleNamespace()),
    ):
        fake_model.text_encoder = SimpleNamespace(model_name="bert-base-multilingual-uncased")
        result = me.cli(
            [
                "--checkpoint",
                "ckpt.pt",
                "--keywords",
                str(keywords_file),
                "--tedlium-dir",
                str(tmp_path),
                "--output",
                str(output_path),
                "--n-samples",
                "1",
                "--top-k",
                "1",
                "--threshold",
                "0.5",
                "--keyword-subset-size",
                "10",
                "--device",
                "cpu",
            ]
        )

    assert output_path.exists()
    assert result["best_setting"] is not None
    assert result["n_samples_effective"] == 1


def test_build_arg_parser_dataset_default_tedlium() -> None:
    parser = me.build_arg_parser()
    args = parser.parse_args(
        [
            "--checkpoint",
            "ckpt.pt",
            "--keywords",
            "kw.json",
            "--output",
            "out.json",
        ]
    )
    assert args.dataset == "tedlium"
    assert args.earnings22_split == "test"
    assert args.earnings22_dir is None
    assert args.tedlium_dir is None


def test_build_arg_parser_dataset_earnings22() -> None:
    parser = me.build_arg_parser()
    args = parser.parse_args(
        [
            "--checkpoint",
            "ckpt.pt",
            "--keywords",
            "kw.json",
            "--output",
            "out.json",
            "--dataset",
            "earnings22",
            "--earnings22-dir",
            "/tmp/e22",
            "--earnings22-split",
            "validation",
        ]
    )
    assert args.dataset == "earnings22"
    assert args.earnings22_dir == "/tmp/e22"
    assert args.earnings22_split == "validation"


def test_build_arg_parser_dataset_invalid_choice() -> None:
    parser = me.build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--checkpoint",
                "ckpt.pt",
                "--keywords",
                "kw.json",
                "--output",
                "out.json",
                "--dataset",
                "librispeech",
            ]
        )


def _make_fake_earnings22_dataset() -> list[dict]:
    import numpy as np

    sr = 16000

    def _audio(seconds: float, value: float = 0.1) -> dict:
        n = int(seconds * sr)
        return {"array": np.full(n, value, dtype=np.float32), "sampling_rate": sr}

    return [
        {
            "segment_id": "e22_0",
            "transcription": "alpha beta gamma",
            "audio": _audio(2.0),
        },
        {
            "segment_id": "e22_1",
            "transcription": "delta epsilon",
            "audio": _audio(3.0),
        },
        {
            "segment_id": "e22_2",
            "transcription": "alpha alpha beta",
            "audio": _audio(2.5),
        },
        {
            "segment_id": "e22_3",
            "transcription": "no matching token",
            "audio": _audio(1.5),
        },
        {
            "segment_id": "e22_4",
            "transcription": "alpha gamma",
            "audio": _audio(2.0),
        },
        {
            "segment_id": "e22_5",
            "transcription": "beta gamma",
            "audio": _audio(2.0),
        },
        {
            "segment_id": "e22_6",
            "transcription": "another sentence with nothing",
            "audio": _audio(1.5),
        },
        {
            "segment_id": "e22_7",
            "transcription": "alpha word",
            "audio": _audio(2.0),
        },
        {
            "segment_id": "e22_8",
            "transcription": "alpha beta",
            "audio": _audio(2.0),
        },
        {
            "segment_id": "e22_9_too_short",
            "transcription": "alpha",
            "audio": _audio(0.1),
        },
    ]


def test_stratified_sample_earnings22_returns_expected_schema() -> None:
    pytest.importorskip("spacy")
    try:
        import spacy

        try:
            spacy.load("en_core_web_md")
        except OSError:
            spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("no spaCy English model installed")

    fake_ds = _make_fake_earnings22_dataset()
    keywords_lemmas = {"alpha", "beta", "gamma", "delta", "epsilon"}

    samples = me.stratified_sample_earnings22(
        earnings22_dir=None,
        earnings22_split="test",
        keywords_lemmas=keywords_lemmas,
        n_samples=6,
        seed=42,
        min_audio_seconds=1.0,
        max_audio_seconds=30.0,
        dataset=fake_ds,
    )

    assert len(samples) >= 1
    for s in samples:
        assert set(s.keys()) == {
            "sample_id",
            "audio_array",
            "sample_rate",
            "ref_text",
            "oracle_kw_lemmas",
        }
        assert isinstance(s["sample_id"], str)
        assert s["sample_rate"] == 16000
        assert hasattr(s["audio_array"], "shape")
        assert isinstance(s["ref_text"], str)
        assert isinstance(s["oracle_kw_lemmas"], list)
        assert s["sample_id"] != "e22_9_too_short"


def test_stratified_sample_earnings22_respects_duration_filter() -> None:
    pytest.importorskip("spacy")
    try:
        import spacy

        try:
            spacy.load("en_core_web_md")
        except OSError:
            spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("no spaCy English model installed")

    fake_ds = _make_fake_earnings22_dataset()
    samples = me.stratified_sample_earnings22(
        earnings22_dir=None,
        earnings22_split="test",
        keywords_lemmas={"alpha"},
        n_samples=10,
        seed=42,
        min_audio_seconds=2.2,
        max_audio_seconds=30.0,
        dataset=fake_ds,
    )

    for s in samples:
        n = s["audio_array"].shape[0]
        duration = n / s["sample_rate"]
        assert duration >= 2.2


def test_cli_dispatches_to_earnings22(tmp_path) -> None:
    import json

    keywords_payload = {
        "keywords": [
            {"lemma": "a", "surface_top": "a", "score": 1.0},
            {"lemma": "b", "surface_top": "b", "score": 0.5},
        ]
    }
    keywords_file = tmp_path / "keywords.json"
    keywords_file.write_text(json.dumps(keywords_payload))

    fake_samples = [
        {
            "sample_id": "e22_x",
            "audio_array": [0.0],
            "sample_rate": 16000,
            "ref_text": "",
            "oracle_kw_lemmas": ["a"],
        }
    ]
    keyword_emb = torch.eye(2)
    pooled = torch.tensor([[1.0, 0.0]])
    fake_model = _FakeGLCLAPModel(pooled)
    output_path = tmp_path / "out.json"

    captured: dict = {}

    def _fake_e22(**kwargs):
        captured.update(kwargs)
        return fake_samples

    with (
        patch.object(me, "_load_glclap", return_value=(fake_model, {})),
        patch.object(me, "stratified_sample_earnings22", side_effect=_fake_e22),
        patch.object(me, "stratified_sample") as fake_ted,
        patch(
            "src.keyword_biasing.inference.retrieval.compute_keyword_embeddings",
            return_value=keyword_emb,
        ),
        patch("transformers.BertTokenizer.from_pretrained", return_value=SimpleNamespace()),
    ):
        fake_model.text_encoder = SimpleNamespace(model_name="bert-base-multilingual-uncased")
        result = me.cli(
            [
                "--checkpoint",
                "ckpt.pt",
                "--keywords",
                str(keywords_file),
                "--output",
                str(output_path),
                "--dataset",
                "earnings22",
                "--earnings22-dir",
                str(tmp_path / "e22cache"),
                "--earnings22-split",
                "test",
                "--n-samples",
                "1",
                "--top-k",
                "1",
                "--threshold",
                "0.5",
                "--keyword-subset-size",
                "10",
                "--device",
                "cpu",
            ]
        )

    fake_ted.assert_not_called()
    assert captured["earnings22_split"] == "test"
    assert captured["earnings22_dir"] == str(tmp_path / "e22cache")
    assert output_path.exists()
    assert result["config"]["dataset"] == "earnings22"
    assert result["n_samples_effective"] == 1


def test_cli_tedlium_without_dir_raises(tmp_path) -> None:
    import json

    keywords_payload = {"keywords": [{"lemma": "a", "surface_top": "a", "score": 1.0}]}
    keywords_file = tmp_path / "keywords.json"
    keywords_file.write_text(json.dumps(keywords_payload))

    fake_model = _FakeGLCLAPModel(torch.tensor([[1.0]]))
    fake_model.text_encoder = SimpleNamespace(model_name="bert-base-multilingual-uncased")

    with (
        patch.object(me, "_load_glclap", return_value=(fake_model, {})),
        patch(
            "src.keyword_biasing.inference.retrieval.compute_keyword_embeddings",
            return_value=torch.eye(1),
        ),
        patch("transformers.BertTokenizer.from_pretrained", return_value=SimpleNamespace()),
    ):
        with pytest.raises(ValueError, match="--tedlium-dir"):
            me.cli(
                [
                    "--checkpoint",
                    "ckpt.pt",
                    "--keywords",
                    str(keywords_file),
                    "--output",
                    str(tmp_path / "out.json"),
                    "--dataset",
                    "tedlium",
                    "--device",
                    "cpu",
                ]
            )
