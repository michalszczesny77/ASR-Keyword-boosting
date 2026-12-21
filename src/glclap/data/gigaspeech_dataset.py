"""GigaSpeech dataset loading utilities for GLCLAP training."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from src.glclap.data.dataset import (
    DatasetIndexView,
    LibriSpeechSample,
    build_train_validation_indices,
)

_WHITESPACE_RE = re.compile(r"\s+")
_NOISE_TAG_RE = re.compile(r"<(?:noise|laugh|cough|music|other|sil)>", re.IGNORECASE)
_PUNCT_TAG_RE = re.compile(
    r"<(?:comma|period|questionmark|exclamationpoint|exclamationmark)>",
    re.IGNORECASE,
)


def clean_gigaspeech_transcript(transcript: str) -> str:
    """Strip GigaSpeech inline tokens and normalize whitespace + case."""

    lowered = transcript.lower()
    without_noise = _NOISE_TAG_RE.sub(" ", lowered)
    without_punct = _PUNCT_TAG_RE.sub(" ", without_noise)
    collapsed = _WHITESPACE_RE.sub(" ", without_punct).strip()
    return collapsed


def _safe_sample_id(raw_id: Any, index: int) -> str:
    if raw_id is None:
        return f"gigaspeech_{index}"
    return str(raw_id)


class GigaSpeechDataset(Dataset[LibriSpeechSample]):
    """Wrap a single GigaSpeech HF Arrow split saved via `Dataset.save_to_disk`.

    Mirrors the public API of ``CombinedLibriSpeechDataset`` so the existing
    collator + audio-length bucketing sampler work unchanged.
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str,
        *,
        sample_rate: int = 16000,
        min_audio_seconds: float | None = None,
        max_audio_seconds: float | None = None,
        index_cache_path: str | Path | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.expected_sample_rate = sample_rate
        self.min_audio_seconds = min_audio_seconds
        self.max_audio_seconds = max_audio_seconds

        self.split_dir = self.data_root / split
        if not self.split_dir.exists():
            raise FileNotFoundError(
                f"GigaSpeech split not found at {self.split_dir}. "
                f"Expected an HF Arrow dataset produced by Dataset.save_to_disk."
            )

        self._hf_dataset = None
        self._index = self._build_or_load_index(index_cache_path)

    @staticmethod
    def _default_index_cache_path(data_root: Path, split: str) -> Path:
        return data_root / f"index_cache_{split}.json"

    def _resolve_index_cache_path(self, override: str | Path | None) -> Path:
        if override is None:
            return self._default_index_cache_path(self.data_root, self.split)
        raw = str(override)
        if "{split}" in raw:
            raw = raw.replace("{split}", self.split)
        return Path(raw)

    def _build_or_load_index(self, index_cache_path: str | Path | None) -> list[dict[str, Any]]:
        cache_path = self._resolve_index_cache_path(index_cache_path)
        if self._cache_is_fresh(cache_path):
            print(
                f"Loading GigaSpeech index from cache {cache_path} ...",
                flush=True,
            )
            with cache_path.open("r", encoding="utf-8") as handle:
                rows = json.load(handle)
            filtered = self._apply_duration_filter(rows)
            print(
                f"Loaded {len(rows)} samples ({len(filtered)} after duration filter).",
                flush=True,
            )
            return filtered

        print(
            f"Building GigaSpeech index for split={self.split} (no fresh cache) ...",
            flush=True,
        )
        rows = self._scan_dataset()
        self._save_cache(cache_path, rows)
        filtered = self._apply_duration_filter(rows)
        print(
            f"Indexed {len(rows)} samples ({len(filtered)} after duration filter).",
            flush=True,
        )
        return filtered

    def _cache_is_fresh(self, cache_path: Path) -> bool:
        if not cache_path.exists():
            return False
        try:
            cache_mtime = cache_path.stat().st_mtime
            dataset_mtime = self.split_dir.stat().st_mtime
        except OSError:
            return False
        return cache_mtime >= dataset_mtime

    def _load_hf_dataset(self):
        if self._hf_dataset is not None:
            return self._hf_dataset
        try:
            from datasets import load_from_disk
        except ImportError as error:
            raise ImportError(
                "The `datasets` package is required for GigaSpeechDataset. "
                "Install it via requirements_keyword_biasing.txt."
            ) from error
        self._hf_dataset = load_from_disk(str(self.split_dir))
        return self._hf_dataset

    def _scan_dataset(self) -> list[dict[str, Any]]:
        ds = self._load_hf_dataset()
        rows: list[dict[str, Any]] = []
        id_fields = ("segment_id", "id", "utt_id", "utterance_id")
        for index in range(len(ds)):
            row = ds[index]
            audio = row.get("audio") or {}
            array = audio.get("array")
            sr = int(audio.get("sampling_rate") or self.expected_sample_rate)
            num_frames = len(array) if array is not None else 0
            duration_s = num_frames / float(sr) if sr > 0 else 0.0
            raw_id = next((row.get(key) for key in id_fields if row.get(key)), None)
            sample_id = _safe_sample_id(raw_id, index)
            transcript = clean_gigaspeech_transcript(str(row.get("text", "")))
            rows.append(
                {
                    "row_index": index,
                    "sample_id": sample_id,
                    "transcript": transcript,
                    "audio_num_frames": num_frames,
                    "sample_rate": sr,
                    "duration_s": duration_s,
                }
            )
            if (index + 1) % 50000 == 0:
                print(f"  scanned {index + 1}/{len(ds)} rows", flush=True)
        return rows

    def _save_cache(self, cache_path: Path, rows: list[dict[str, Any]]) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(cache_path.suffix + f".{os.getpid()}.tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(rows, handle)
        os.replace(tmp_path, cache_path)
        print(
            f"Saved GigaSpeech index cache ({len(rows)} rows) -> {cache_path}",
            flush=True,
        )

    def _apply_duration_filter(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        filtered: list[dict[str, Any]] = []
        for row in rows:
            if not row.get("transcript"):
                continue
            duration = float(row.get("duration_s", 0.0))
            if self.min_audio_seconds is not None and duration < self.min_audio_seconds:
                continue
            if self.max_audio_seconds is not None and duration > self.max_audio_seconds:
                continue
            filtered.append(row)
        return filtered

    def __len__(self) -> int:
        return len(self._index)

    def get_audio_num_frames(self, index: int) -> int:
        return int(self._index[index]["audio_num_frames"])

    def __getitem__(self, index: int) -> LibriSpeechSample:
        entry = self._index[index]
        ds = self._load_hf_dataset()
        row = ds[int(entry["row_index"])]
        audio = row["audio"]
        array = audio["array"]
        sample_rate = int(audio["sampling_rate"])
        waveform = torch.as_tensor(array, dtype=torch.float32).unsqueeze(0)

        if sample_rate != self.expected_sample_rate:
            import torchaudio

            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=sample_rate,
                new_freq=self.expected_sample_rate,
            )
            sample_rate = self.expected_sample_rate

        transcript = entry["transcript"]
        sample_id = entry["sample_id"]
        return LibriSpeechSample(
            sample_id=sample_id,
            split=self.split,
            waveform=waveform,
            sample_rate=sample_rate,
            transcript=transcript,
            raw_transcript=str(row.get("text", "")),
            speaker_id=0,
            chapter_id=0,
            utterance_id=index,
            audio_num_frames=int(waveform.shape[-1]),
        )


def build_gigaspeech_datasets(
    config: Mapping[str, Any],
) -> dict[str, Dataset[LibriSpeechSample]]:
    """Build train/validation/test datasets for GigaSpeech XL."""

    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    training_cfg = config.get("training", {})

    data_root = data_cfg.get("root") or paths_cfg.get("data_root")
    if not data_root:
        raise ValueError("GigaSpeech dataset requires data.root (or paths.data_root) in config.")

    sample_rate = int(data_cfg.get("sample_rate", 16000))
    train_split = str(data_cfg.get("train_split", "train"))
    validation_split = data_cfg.get("validation_split")
    test_split = str(data_cfg.get("test_split", "test"))
    min_audio_seconds = data_cfg.get("min_audio_seconds")
    max_audio_seconds = data_cfg.get("max_audio_seconds")
    if min_audio_seconds is not None:
        min_audio_seconds = float(min_audio_seconds)
    if max_audio_seconds is not None:
        max_audio_seconds = float(max_audio_seconds)
    index_cache_path = data_cfg.get("index_cache_path")
    validation_fraction = float(data_cfg.get("validation_fraction", 0.0))
    seed = int(training_cfg.get("seed", 13))

    train_dataset = GigaSpeechDataset(
        data_root=data_root,
        split=train_split,
        sample_rate=sample_rate,
        min_audio_seconds=min_audio_seconds,
        max_audio_seconds=max_audio_seconds,
        index_cache_path=index_cache_path,
    )

    if validation_split:
        validation_dataset: Dataset[LibriSpeechSample] = GigaSpeechDataset(
            data_root=data_root,
            split=str(validation_split),
            sample_rate=sample_rate,
            min_audio_seconds=min_audio_seconds,
            max_audio_seconds=max_audio_seconds,
            index_cache_path=index_cache_path,
        )
        train_view: Dataset[LibriSpeechSample] = train_dataset
    elif validation_fraction > 0.0:
        train_indices, validation_indices = build_train_validation_indices(
            dataset_size=len(train_dataset),
            validation_fraction=validation_fraction,
            seed=seed,
        )
        train_view = DatasetIndexView(train_dataset, train_indices)
        validation_dataset = DatasetIndexView(train_dataset, validation_indices)
    else:
        raise ValueError(
            "GigaSpeech config must set either data.validation_split or "
            "data.validation_fraction > 0."
        )

    test_dataset = GigaSpeechDataset(
        data_root=data_root,
        split=test_split,
        sample_rate=sample_rate,
        min_audio_seconds=min_audio_seconds,
        max_audio_seconds=max_audio_seconds,
        index_cache_path=index_cache_path,
    )

    return {
        "train": train_view,
        "validation": validation_dataset,
        "test": test_dataset,
    }
