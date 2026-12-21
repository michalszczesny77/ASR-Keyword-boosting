"""Tests for the ASR inference orchestrator (run_asr)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.keyword_biasing.inference import run_asr

KEYWORDS_FIXTURE = [
    {"lemma": "climate", "surface_top": "climate"},
    {"lemma": "carbon", "surface_top": "carbon"},
    {"lemma": "emission", "surface_top": "emissions"},
    {"lemma": "patient", "surface_top": "patients"},
    {"lemma": "medicine", "surface_top": "medicine"},
]


def test_lemma_to_surface_uses_surface_top() -> None:
    out = run_asr.lemma_to_surface(KEYWORDS_FIXTURE)
    assert out["emission"] == "emissions"
    assert out["climate"] == "climate"


def test_build_prompt_keywords_no_prompt_returns_empty() -> None:
    out = run_asr.build_prompt_keywords(
        "no_prompt",
        lemma_surface={"a": "a"},
        sample_id="x",
        transcript="anything",
        random_k=5,
        global_seed=42,
    )
    assert out == []


def test_build_prompt_keywords_random_is_deterministic() -> None:
    lemma_surface = run_asr.lemma_to_surface(KEYWORDS_FIXTURE)
    first = run_asr.build_prompt_keywords(
        "random",
        lemma_surface=lemma_surface,
        sample_id="sample-1",
        transcript="",
        random_k=3,
        global_seed=42,
    )
    second = run_asr.build_prompt_keywords(
        "random",
        lemma_surface=lemma_surface,
        sample_id="sample-1",
        transcript="",
        random_k=3,
        global_seed=42,
    )
    assert first == second
    assert len(first) == 3


def test_build_prompt_keywords_random_differs_across_samples() -> None:
    lemma_surface = run_asr.lemma_to_surface(KEYWORDS_FIXTURE)
    a = run_asr.build_prompt_keywords(
        "random",
        lemma_surface=lemma_surface,
        sample_id="sample-A",
        transcript="",
        random_k=3,
        global_seed=42,
    )
    b = run_asr.build_prompt_keywords(
        "random",
        lemma_surface=lemma_surface,
        sample_id="sample-B",
        transcript="",
        random_k=3,
        global_seed=42,
    )
    assert a != b


def test_build_prompt_keywords_oracle_intersects_with_ref() -> None:
    lemma_surface = run_asr.lemma_to_surface(KEYWORDS_FIXTURE)
    out = run_asr.build_prompt_keywords(
        "oracle",
        lemma_surface=lemma_surface,
        sample_id="x",
        transcript="we must act on climate and carbon now",
        random_k=0,
        global_seed=42,
    )
    assert set(out) == {"climate", "carbon"}


def test_build_prompt_keywords_oracle_empty_when_no_match() -> None:
    lemma_surface = run_asr.lemma_to_surface(KEYWORDS_FIXTURE)
    out = run_asr.build_prompt_keywords(
        "oracle",
        lemma_surface=lemma_surface,
        sample_id="x",
        transcript="we say hello world",
        random_k=0,
        global_seed=42,
    )
    assert out == []


def test_build_prompt_keywords_glclap_requires_context() -> None:
    with pytest.raises(ValueError, match="glclap_context"):
        run_asr.build_prompt_keywords(
            "glclap",
            lemma_surface={"a": "a"},
            sample_id="x",
            transcript="",
            random_k=5,
            global_seed=42,
        )


def test_build_prompt_keywords_glclap_requires_audio_array() -> None:
    ctx = run_asr.GLCLAPContext(
        model=object(),
        keyword_surface_forms=["x"],
        keyword_embeddings=None,
        mode="top_k",
        top_k=1,
        threshold=None,
        sample_rate=16000,
        device="cpu",
    )
    with pytest.raises(ValueError, match="audio_array"):
        run_asr.build_prompt_keywords(
            "glclap",
            lemma_surface={"a": "a"},
            sample_id="x",
            transcript="",
            random_k=5,
            global_seed=42,
            glclap_context=ctx,
        )


def test_build_prompt_keywords_glclap_calls_retrieve(monkeypatch) -> None:
    import numpy as np

    ctx = run_asr.GLCLAPContext(
        model=object(),
        keyword_surface_forms=["alpha", "beta", "gamma"],
        keyword_embeddings=None,
        mode="top_k",
        top_k=2,
        threshold=None,
        sample_rate=16000,
        device="cpu",
    )

    captured: dict = {}

    def fake_retrieve(audio, keyword_list, embeddings, model, **kwargs):
        captured["audio"] = audio
        captured["keyword_list"] = keyword_list
        captured["kwargs"] = kwargs
        return ["alpha", "gamma"]

    monkeypatch.setattr(
        "src.keyword_biasing.inference.retrieval.retrieve_per_sample",
        fake_retrieve,
    )

    audio = np.zeros(16000, dtype=np.float32)
    out = run_asr.build_prompt_keywords(
        "glclap",
        lemma_surface={},
        sample_id="x",
        transcript="",
        random_k=0,
        global_seed=42,
        audio_array=audio,
        glclap_context=ctx,
    )
    assert out == ["alpha", "gamma"]
    assert captured["keyword_list"] == ["alpha", "beta", "gamma"]
    assert captured["kwargs"]["mode"] == "top_k"
    assert captured["kwargs"]["top_k"] == 2
    assert captured["kwargs"]["threshold"] is None
    assert captured["kwargs"]["sample_rate"] == 16000


def test_format_prompt_for_backend_whisper_string() -> None:
    out = run_asr.format_prompt_for_backend("whisper", ["climate", "carbon"])
    assert isinstance(out, str)
    assert "climate" in out and "carbon" in out


def test_format_prompt_for_backend_empty_returns_none() -> None:
    assert run_asr.format_prompt_for_backend("whisper", []) is None


def test_collect_processed_ids_missing_file_returns_empty(tmp_path: Path) -> None:
    assert run_asr.collect_processed_ids(tmp_path / "missing.jsonl") == set()


def test_collect_processed_ids_reads_sample_ids(tmp_path: Path) -> None:
    p = tmp_path / "out.jsonl"
    p.write_text(
        json.dumps({"sample_id": "a", "hyp": "x"})
        + "\n"
        + json.dumps({"sample_id": "b", "hyp": "y"})
        + "\n"
    )
    assert run_asr.collect_processed_ids(p) == {"a", "b"}


def test_collect_processed_ids_skips_malformed_lines(tmp_path: Path) -> None:
    p = tmp_path / "out.jsonl"
    p.write_text("not json\n" + json.dumps({"sample_id": "a"}) + "\n" + "\n")
    assert run_asr.collect_processed_ids(p) == {"a"}


class _StubBackend:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def transcribe(self, audio, *, sample_rate=16000, prompt=None):
        self.calls.append({"sample_rate": sample_rate, "prompt": prompt})
        return {"hyp": "stub hyp", "wall_time_s": 0.123}


def _make_sample(sid: str, ref: str, speaker: str = "spkX"):
    import numpy as np

    sr = 16000
    audio = np.zeros(sr, dtype=np.float32)
    return {
        "sample_id": sid,
        "audio_bytes": _wav_bytes(audio, sr),
        "audio_sample_rate": sr,
        "ref": ref,
        "speaker_id": speaker,
    }


def _wav_bytes(audio, sample_rate: int) -> bytes:
    import io

    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV")
    return buf.getvalue()


def test_run_writes_jsonl_schema(tmp_path: Path) -> None:
    pytest.importorskip("soundfile")
    backend = _StubBackend()
    samples = [_make_sample("s1", "we must act on climate")]
    out_path = tmp_path / "out.jsonl"

    run_asr.run(
        samples=samples,
        backend=backend,
        model="whisper",
        prompt_config="oracle",
        lemma_surface=run_asr.lemma_to_surface(KEYWORDS_FIXTURE),
        random_k=3,
        global_seed=42,
        output_path=out_path,
        num_samples=-1,
        processed_ids=set(),
    )

    lines = [json.loads(line) for line in out_path.read_text().splitlines() if line]
    assert len(lines) == 1
    row = lines[0]
    expected_keys = {
        "sample_id",
        "duration_s",
        "speaker_id",
        "ref",
        "hyp",
        "model",
        "config",
        "prompt_keywords",
        "n_prompt_keywords",
        "asr_temperature",
        "wall_time_s",
    }
    assert expected_keys.issubset(row.keys())
    assert row["model"] == "whisper-large-v3"
    assert row["config"] == "oracle"
    assert row["asr_temperature"] == 0.0
    assert row["hyp"] == "stub hyp"
    assert set(row["prompt_keywords"]) == {"climate"}
    assert row["n_prompt_keywords"] == 1


def test_run_skips_processed_ids(tmp_path: Path) -> None:
    pytest.importorskip("soundfile")
    backend = _StubBackend()
    samples = [
        _make_sample("s1", "we must act on climate"),
        _make_sample("s2", "carbon and emissions"),
    ]
    out_path = tmp_path / "out.jsonl"
    out_path.write_text(json.dumps({"sample_id": "s1", "hyp": "prev"}) + "\n")

    run_asr.run(
        samples=samples,
        backend=backend,
        model="whisper",
        prompt_config="no_prompt",
        lemma_surface=run_asr.lemma_to_surface(KEYWORDS_FIXTURE),
        random_k=3,
        global_seed=42,
        output_path=out_path,
        num_samples=-1,
        processed_ids={"s1"},
    )

    lines = [json.loads(line) for line in out_path.read_text().splitlines() if line]
    sids = [row["sample_id"] for row in lines]
    assert sids == ["s1", "s2"]
    assert len(backend.calls) == 1


def test_run_respects_num_samples(tmp_path: Path) -> None:
    pytest.importorskip("soundfile")
    backend = _StubBackend()
    samples = [_make_sample(f"s{i}", "hello world") for i in range(5)]
    out_path = tmp_path / "out.jsonl"

    run_asr.run(
        samples=samples,
        backend=backend,
        model="whisper",
        prompt_config="no_prompt",
        lemma_surface={},
        random_k=0,
        global_seed=42,
        output_path=out_path,
        num_samples=2,
        processed_ids=set(),
    )

    lines = [line for line in out_path.read_text().splitlines() if line]
    assert len(lines) == 2


def _glclap_keywords_fixture() -> list[dict]:
    return [
        {"lemma": "climate", "surface_top": "climate", "score": 9.0},
        {"lemma": "carbon", "surface_top": "carbon", "score": 8.0},
        {"lemma": "emission", "surface_top": "emissions", "score": 7.0},
        {"lemma": "patient", "surface_top": "patients", "score": 6.0},
    ]


def test_select_glclap_keyword_subset_caps_at_subset_size() -> None:
    keywords = _glclap_keywords_fixture()
    lemmas, surfaces = run_asr._select_glclap_keyword_subset(keywords, subset_size=2)
    assert lemmas == ["climate", "carbon"]
    assert surfaces == ["climate", "carbon"]


def test_select_glclap_keyword_subset_zero_keeps_all() -> None:
    keywords = _glclap_keywords_fixture()
    lemmas, surfaces = run_asr._select_glclap_keyword_subset(keywords, subset_size=0)
    assert len(lemmas) == len(keywords)
    assert surfaces[-1] == "patients"


def test_build_glclap_context_missing_checkpoint_path_raises() -> None:
    with pytest.raises(ValueError, match="checkpoint_path"):
        run_asr.build_glclap_context(
            keywords=_glclap_keywords_fixture(),
            glclap_cfg={"mode": "top_k", "top_k": 5},
            device="cpu",
        )


def test_build_glclap_context_missing_checkpoint_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="GLCLAP checkpoint not found"):
        run_asr.build_glclap_context(
            keywords=_glclap_keywords_fixture(),
            glclap_cfg={
                "checkpoint_path": str(tmp_path / "missing.pt"),
                "mode": "top_k",
                "top_k": 5,
            },
            device="cpu",
        )


def test_build_glclap_context_top_k_mode_requires_top_k(tmp_path: Path) -> None:
    ckpt = tmp_path / "fake.pt"
    ckpt.write_bytes(b"\x00")
    with pytest.raises(ValueError, match="top_k"):
        run_asr.build_glclap_context(
            keywords=_glclap_keywords_fixture(),
            glclap_cfg={"checkpoint_path": str(ckpt), "mode": "top_k"},
            device="cpu",
        )


def test_build_glclap_context_threshold_mode_requires_threshold(tmp_path: Path) -> None:
    ckpt = tmp_path / "fake.pt"
    ckpt.write_bytes(b"\x00")
    with pytest.raises(ValueError, match="threshold"):
        run_asr.build_glclap_context(
            keywords=_glclap_keywords_fixture(),
            glclap_cfg={"checkpoint_path": str(ckpt), "mode": "threshold"},
            device="cpu",
        )


def test_build_glclap_context_unknown_mode_raises(tmp_path: Path) -> None:
    ckpt = tmp_path / "fake.pt"
    ckpt.write_bytes(b"\x00")
    with pytest.raises(ValueError, match=r"top_k.*threshold"):
        run_asr.build_glclap_context(
            keywords=_glclap_keywords_fixture(),
            glclap_cfg={"checkpoint_path": str(ckpt), "mode": "weird"},
            device="cpu",
        )


def test_build_glclap_context_loads_model_and_uses_cache(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import torch

    keywords = _glclap_keywords_fixture()
    surface_forms = [kw["surface_top"] for kw in keywords[:3]]
    cached_emb = torch.arange(3 * 4, dtype=torch.float32).reshape(3, 4)
    cache_file = tmp_path / "cache.pt"
    torch.save(
        {"surface_forms": surface_forms, "embeddings": cached_emb},
        cache_file,
    )

    ckpt_file = tmp_path / "ckpt.pt"
    fake_model_state = {"foo": torch.zeros(1)}
    torch.save(
        {
            "model_state_dict": fake_model_state,
            "config": {"model": {"audio_encoder_name": "AUDIO", "text_encoder_name": "TEXT"}},
        },
        ckpt_file,
    )

    class _FakeProjectionHeads:
        def state_dict(self) -> dict:
            return {}

    class _FakeModel:
        def __init__(self) -> None:
            self.projection_heads = _FakeProjectionHeads()
            self.loaded_state: dict | None = None
            self.eval_called = False
            self.device_target: str | None = None

        def load_state_dict(self, state) -> None:
            self.loaded_state = state

        def to(self, device):
            self.device_target = device
            return self

        def eval(self):
            self.eval_called = True
            return self

    fake_model = _FakeModel()

    def fake_build_model(_cfg):
        return fake_model

    monkeypatch.setattr(
        "src.glclap.models.glclap.build_glclap_model",
        fake_build_model,
    )

    compute_calls: list[dict] = []

    def fake_compute_embeddings(*args, **kwargs):
        compute_calls.append({"args": args, "kwargs": kwargs})
        return cached_emb.clone()

    monkeypatch.setattr(
        "src.keyword_biasing.inference.retrieval.compute_keyword_embeddings",
        fake_compute_embeddings,
    )

    ctx = run_asr.build_glclap_context(
        keywords=keywords,
        glclap_cfg={
            "checkpoint_path": str(ckpt_file),
            "mode": "top_k",
            "top_k": 5,
            "keyword_subset_size": 3,
            "embedding_cache_path": str(cache_file),
            "sample_rate": 16000,
        },
        device="cpu",
    )

    assert fake_model.loaded_state == fake_model_state
    assert fake_model.device_target == "cpu"
    assert fake_model.eval_called is True
    assert ctx.keyword_surface_forms == surface_forms
    assert torch.equal(ctx.keyword_embeddings, cached_emb)
    assert ctx.mode == "top_k"
    assert ctx.top_k == 5
    assert ctx.threshold is None
    assert compute_calls == []


def test_build_glclap_context_computes_and_writes_cache_when_missing(
    monkeypatch, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    import torch

    keywords = _glclap_keywords_fixture()
    surface_forms = [kw["surface_top"] for kw in keywords[:2]]
    ckpt_file = tmp_path / "ckpt.pt"
    torch.save(
        {
            "model_state_dict": {},
            "config": {"model": {"audio_encoder_name": "AUDIO", "text_encoder_name": "TEXT"}},
        },
        ckpt_file,
    )
    cache_file = tmp_path / "fresh_cache.pt"

    class _FakeTextEncoder:
        model_name = "bert-base-multilingual-cased"

    class _FakeProjectionHeads:
        def state_dict(self) -> dict:
            return {}

    class _FakeModel:
        def __init__(self) -> None:
            self.projection_heads = _FakeProjectionHeads()
            self.text_encoder = _FakeTextEncoder()

        def load_state_dict(self, state) -> None:
            pass

        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(
        "src.glclap.models.glclap.build_glclap_model",
        lambda _cfg: _FakeModel(),
    )

    class _FakeTokenizer:
        @classmethod
        def from_pretrained(cls, *_a, **_k):
            return cls()

    monkeypatch.setattr("transformers.BertTokenizer", _FakeTokenizer)

    computed = torch.ones(2, 4, dtype=torch.float32)

    captured: dict = {}

    def fake_compute_embeddings(surfaces, model, tokenizer, *, device, batch_size, max_length):
        captured["surfaces"] = list(surfaces)
        captured["device"] = device
        captured["batch_size"] = batch_size
        captured["max_length"] = max_length
        return computed

    monkeypatch.setattr(
        "src.keyword_biasing.inference.retrieval.compute_keyword_embeddings",
        fake_compute_embeddings,
    )

    ctx = run_asr.build_glclap_context(
        keywords=keywords,
        glclap_cfg={
            "checkpoint_path": str(ckpt_file),
            "mode": "threshold",
            "threshold": 0.4,
            "keyword_subset_size": 2,
            "embedding_cache_path": str(cache_file),
            "text_max_length": 24,
            "embedding_batch_size": 64,
        },
        device="cpu",
    )

    assert captured["surfaces"] == surface_forms
    assert captured["batch_size"] == 64
    assert captured["max_length"] == 24
    assert ctx.mode == "threshold"
    assert ctx.threshold == 0.4
    assert ctx.top_k is None
    assert cache_file.exists()

    saved = torch.load(cache_file, weights_only=False)
    assert saved["surface_forms"] == surface_forms
    assert torch.equal(saved["embeddings"], computed)


def test_build_glclap_context_recomputes_when_cache_surfaces_differ(
    monkeypatch, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    import torch

    keywords = _glclap_keywords_fixture()
    cache_file = tmp_path / "stale.pt"
    torch.save(
        {
            "surface_forms": ["different", "list"],
            "embeddings": torch.zeros(2, 4),
        },
        cache_file,
    )

    ckpt_file = tmp_path / "ckpt.pt"
    torch.save(
        {
            "model_state_dict": {},
            "config": {"model": {"audio_encoder_name": "A", "text_encoder_name": "T"}},
        },
        ckpt_file,
    )

    class _FakeTextEncoder:
        model_name = "bert-base-multilingual-cased"

    class _FakeProjectionHeads:
        def state_dict(self) -> dict:
            return {}

    class _FakeModel:
        def __init__(self) -> None:
            self.projection_heads = _FakeProjectionHeads()
            self.text_encoder = _FakeTextEncoder()

        def load_state_dict(self, state) -> None:
            pass

        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(
        "src.glclap.models.glclap.build_glclap_model",
        lambda _cfg: _FakeModel(),
    )

    class _FakeTokenizer:
        @classmethod
        def from_pretrained(cls, *_a, **_k):
            return cls()

    monkeypatch.setattr("transformers.BertTokenizer", _FakeTokenizer)

    fresh = torch.full((4, 4), 2.0)

    def fake_compute_embeddings(surfaces, *_args, **_kwargs):
        return fresh

    monkeypatch.setattr(
        "src.keyword_biasing.inference.retrieval.compute_keyword_embeddings",
        fake_compute_embeddings,
    )

    ctx = run_asr.build_glclap_context(
        keywords=keywords,
        glclap_cfg={
            "checkpoint_path": str(ckpt_file),
            "mode": "top_k",
            "top_k": 3,
            "keyword_subset_size": 0,
            "embedding_cache_path": str(cache_file),
        },
        device="cpu",
    )

    assert torch.equal(ctx.keyword_embeddings, fresh)
    saved = torch.load(cache_file, weights_only=False)
    assert saved["surface_forms"] == ctx.keyword_surface_forms
    assert torch.equal(saved["embeddings"], fresh)


def test_run_uses_glclap_context_for_glclap_config(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    ctx = run_asr.GLCLAPContext(
        model=object(),
        keyword_surface_forms=["climate", "carbon", "patients"],
        keyword_embeddings=None,
        mode="top_k",
        top_k=2,
        threshold=None,
        sample_rate=16000,
        device="cpu",
    )

    def fake_retrieve(audio, keyword_list, embeddings, model, **kwargs):
        return ["climate", "carbon"]

    monkeypatch.setattr(
        "src.keyword_biasing.inference.retrieval.retrieve_per_sample",
        fake_retrieve,
    )

    backend = _StubBackend()
    samples = [_make_sample("s1", "any reference text")]
    out_path = tmp_path / "out.jsonl"

    run_asr.run(
        samples=samples,
        backend=backend,
        model="whisper",
        prompt_config="glclap",
        lemma_surface={},
        random_k=0,
        global_seed=42,
        output_path=out_path,
        num_samples=-1,
        processed_ids=set(),
        glclap_context=ctx,
    )

    lines = [json.loads(line) for line in out_path.read_text().splitlines() if line]
    assert len(lines) == 1
    row = lines[0]
    assert row["config"] == "glclap"
    assert row["prompt_keywords"] == ["climate", "carbon"]
    assert row["n_prompt_keywords"] == 2
    assert "climate" in (backend.calls[0]["prompt"] or "")
