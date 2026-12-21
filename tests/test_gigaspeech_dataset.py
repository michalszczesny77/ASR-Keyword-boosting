"""Smoke tests for the GigaSpeech dataset adapter.

These tests do NOT require the actual GigaSpeech dataset to be present locally
(the dataset is too large to bundle with the repository).
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import pytest

from src.glclap.data.gigaspeech_dataset import (
    GigaSpeechDataset,
    build_gigaspeech_datasets,
    clean_gigaspeech_transcript,
)

DATASETS_AVAILABLE = importlib.util.find_spec("datasets") is not None


def test_clean_transcript_strips_noise_tags() -> None:
    text = "HELLO <NOISE> world <LAUGH> there"
    assert clean_gigaspeech_transcript(text) == "hello world there"


def test_clean_transcript_strips_all_tag_types() -> None:
    text = "the <COUGH> patient <MUSIC> said <OTHER> something <SIL>"
    cleaned = clean_gigaspeech_transcript(text)
    for tag in ("<cough>", "<music>", "<other>", "<sil>"):
        assert tag not in cleaned
    assert "patient" in cleaned
    assert "said" in cleaned


def test_clean_transcript_drops_punctuation_tokens() -> None:
    text = "hello <COMMA> world <PERIOD> how are you <QUESTIONMARK> wow <EXCLAMATIONPOINT>"
    cleaned = clean_gigaspeech_transcript(text)
    for tag in ("<comma>", "<period>", "<questionmark>", "<exclamationpoint>"):
        assert tag not in cleaned
    assert "hello world how are you wow" == cleaned


def test_clean_transcript_lowercases_and_collapses_whitespace() -> None:
    text = "  THIS    Is   A    Test  "
    assert clean_gigaspeech_transcript(text) == "this is a test"


def test_clean_transcript_handles_empty() -> None:
    assert clean_gigaspeech_transcript("") == ""
    assert clean_gigaspeech_transcript("   ") == ""
    assert clean_gigaspeech_transcript("<NOISE> <LAUGH>") == ""


def test_clean_transcript_keeps_contractions() -> None:
    text = "don't stop <EXCLAMATIONPOINT> it's fine"
    cleaned = clean_gigaspeech_transcript(text)
    assert "don't" in cleaned
    assert "it's" in cleaned
    assert "<exclamationpoint>" not in cleaned
    assert cleaned == "don't stop it's fine"


def test_gigaspeech_dataset_raises_for_missing_split(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="GigaSpeech split not found"):
        GigaSpeechDataset(data_root=tmp_path, split="train")


def test_build_gigaspeech_datasets_requires_data_root() -> None:
    config: dict = {"data": {"dataset": "gigaspeech"}, "training": {"seed": 13}}
    with pytest.raises(ValueError, match=r"data\.root"):
        build_gigaspeech_datasets(config)


def test_dataset_raises_importerror_when_datasets_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import sys
    import time

    split_dir = tmp_path / "train"
    split_dir.mkdir()
    cache_path = tmp_path / "index_cache_train.json"
    cache_path.write_text(json.dumps([]), encoding="utf-8")
    future_mtime = time.time() + 3600
    import os

    os.utime(cache_path, (future_mtime, future_mtime))

    ds = GigaSpeechDataset(data_root=tmp_path, split="train")

    monkeypatch.setitem(sys.modules, "datasets", None)

    with pytest.raises(ImportError, match="datasets"):
        ds._load_hf_dataset()


def test_public_api_exports() -> None:
    from src.glclap.data import (
        GigaSpeechDataset as exported_dataset,
    )
    from src.glclap.data import (
        build_gigaspeech_dataloaders as exported_loaders,
    )
    from src.glclap.data import (
        build_gigaspeech_datasets as exported_builder,
    )
    from src.glclap.data import (
        clean_gigaspeech_transcript as exported_cleaner,
    )

    assert exported_dataset is GigaSpeechDataset
    assert exported_builder is build_gigaspeech_datasets
    assert exported_cleaner is clean_gigaspeech_transcript
    assert callable(exported_loaders)
