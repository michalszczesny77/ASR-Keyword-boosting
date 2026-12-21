"""Tests for ASR backends (Whisper). Real models are mocked."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from src.keyword_biasing.inference.asr_backends.base import ASRBackend


def test_abc_cannot_instantiate_without_transcribe() -> None:
    class BadBackend(ASRBackend):
        pass

    with pytest.raises(TypeError):
        BadBackend()


def test_abc_subclass_with_transcribe_can_instantiate() -> None:
    class GoodBackend(ASRBackend):
        def transcribe(self, audio, *, sample_rate=16000, prompt=None):
            return {"hyp": "ok", "wall_time_s": 0.0}

    backend = GoodBackend()
    out = backend.transcribe("x")
    assert out["hyp"] == "ok"


class _FakeWhisperSegment:
    def __init__(self, text: str, no_speech_prob: float = 0.1) -> None:
        self.text = text
        self.no_speech_prob = no_speech_prob


class _FakeWhisperInfo:
    language = "en"


class _FakeWhisperModel:
    def __init__(self, *args, **kwargs) -> None:
        self.init_args = args
        self.init_kwargs = kwargs
        self.last_call_kwargs: dict | None = None

    def transcribe(self, audio, **kwargs):
        self.last_call_kwargs = {"audio": audio, **kwargs}
        return (
            iter([_FakeWhisperSegment(" hello "), _FakeWhisperSegment("world")]),
            _FakeWhisperInfo(),
        )


def _install_fake_faster_whisper(monkeypatch: pytest.MonkeyPatch) -> _FakeWhisperModel:
    holder = {}

    def _factory(*args, **kwargs):
        instance = _FakeWhisperModel(*args, **kwargs)
        holder["instance"] = instance
        return instance

    fake_module = types.SimpleNamespace(WhisperModel=_factory)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)
    return holder  # type: ignore[return-value]


def test_whisper_backend_transcribe_returns_expected_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    holder = _install_fake_faster_whisper(monkeypatch)
    from src.keyword_biasing.inference.asr_backends.whisper_backend import WhisperBackend

    backend = WhisperBackend(model_id="large-v3", device="cpu", compute_type="int8")
    out = backend.transcribe("/fake/path.wav", prompt="climate carbon")

    assert set(out) >= {"hyp", "wall_time_s", "language", "no_speech_prob"}
    assert out["hyp"] == "hello world"
    assert out["wall_time_s"] >= 0.0
    assert out["language"] == "en"

    instance = holder["instance"]
    assert instance.last_call_kwargs["initial_prompt"] == "climate carbon"
    # temperature=0.0 expands to the standard fallback ladder (anti-hallucination):
    # faster-whisper retries higher temps when compression-ratio / log-prob trip.
    assert instance.last_call_kwargs["temperature"] == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    assert instance.last_call_kwargs["compression_ratio_threshold"] == 2.4
    assert instance.last_call_kwargs["log_prob_threshold"] == -1.0
    assert instance.last_call_kwargs["language"] == "en"
    assert instance.last_call_kwargs["beam_size"] == 5


def test_whisper_backend_accepts_list_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    holder = _install_fake_faster_whisper(monkeypatch)
    from src.keyword_biasing.inference.asr_backends.whisper_backend import WhisperBackend

    backend = WhisperBackend(device="cpu")
    backend.transcribe("/fake.wav", prompt=["climate", "carbon"])
    assert holder["instance"].last_call_kwargs["initial_prompt"] == "climate carbon"


def test_whisper_backend_no_prompt_passes_none(monkeypatch: pytest.MonkeyPatch) -> None:
    holder = _install_fake_faster_whisper(monkeypatch)
    from src.keyword_biasing.inference.asr_backends.whisper_backend import WhisperBackend

    backend = WhisperBackend(device="cpu")
    backend.transcribe("/fake.wav", prompt=None)
    assert holder["instance"].last_call_kwargs["initial_prompt"] is None


class _RecordingWhisperModel:
    """Fake faster-whisper model that records each transcribe call.

    For each call it returns a deterministic per-call hyp `chunk_<i>` so tests
    can assert hyp concatenation order.
    """

    def __init__(self, *args, **kwargs) -> None:
        self.calls: list[dict] = []

    def transcribe(self, audio, **kwargs):
        idx = len(self.calls)
        self.calls.append({"audio": audio, **kwargs})
        return (
            iter([_FakeWhisperSegment(f" chunk_{idx} ")]),
            _FakeWhisperInfo(),
        )


def _install_recording_faster_whisper(monkeypatch: pytest.MonkeyPatch) -> dict:
    holder: dict = {}

    def _factory(*args, **kwargs):
        instance = _RecordingWhisperModel(*args, **kwargs)
        holder["instance"] = instance
        return instance

    fake_module = types.SimpleNamespace(WhisperModel=_factory)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)
    return holder


def test_whisper_short_audio_single_call(monkeypatch: pytest.MonkeyPatch) -> None:
    holder = _install_recording_faster_whisper(monkeypatch)
    from src.keyword_biasing.inference.asr_backends.whisper_backend import WhisperBackend

    backend = WhisperBackend(
        device="cpu",
        enable_long_form_chunking=True,
        chunk_length_s=30.0,
        chunk_overlap_s=1.0,
    )
    audio = np.zeros(16000 * 20, dtype=np.float32)  # 20s < 60s threshold
    out = backend.transcribe(audio, sample_rate=16000, prompt="climate carbon")

    instance = holder["instance"]
    assert len(instance.calls) == 1
    assert instance.calls[0]["initial_prompt"] == "climate carbon"
    assert out["hyp"] == "chunk_0"


def test_whisper_long_audio_chunked(monkeypatch: pytest.MonkeyPatch) -> None:
    holder = _install_recording_faster_whisper(monkeypatch)
    from src.keyword_biasing.inference.asr_backends.whisper_backend import WhisperBackend

    backend = WhisperBackend(
        device="cpu",
        enable_long_form_chunking=True,
        chunk_length_s=30.0,
        chunk_overlap_s=1.0,
    )
    # 70s: step = 29s, chunks at [0,30), [29,59), [58,70) -> 3 chunks.
    audio = np.zeros(16000 * 70, dtype=np.float32)
    backend.transcribe(audio, sample_rate=16000, prompt="climate carbon")

    instance = holder["instance"]
    assert len(instance.calls) == 3
    for call in instance.calls:
        assert call["initial_prompt"] == "climate carbon"


def test_whisper_long_audio_concatenated_hyp(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_recording_faster_whisper(monkeypatch)
    from src.keyword_biasing.inference.asr_backends.whisper_backend import WhisperBackend

    backend = WhisperBackend(
        device="cpu",
        enable_long_form_chunking=True,
        chunk_length_s=30.0,
        chunk_overlap_s=1.0,
    )
    audio = np.zeros(16000 * 70, dtype=np.float32)
    out = backend.transcribe(audio, sample_rate=16000, prompt="kw")

    assert out["hyp"] == "chunk_0 chunk_1 chunk_2"
    assert out["wall_time_s"] >= 0.0


def test_whisper_long_audio_disabled_uses_single_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    holder = _install_recording_faster_whisper(monkeypatch)
    from src.keyword_biasing.inference.asr_backends.whisper_backend import WhisperBackend

    backend = WhisperBackend(
        device="cpu",
        enable_long_form_chunking=False,
        chunk_length_s=30.0,
    )
    audio = np.zeros(16000 * 70, dtype=np.float32)
    backend.transcribe(audio, sample_rate=16000, prompt="kw")
    assert len(holder["instance"].calls) == 1
