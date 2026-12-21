"""Batch collation and DataLoader helpers for real GLCLAP training."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler, DataLoader, Dataset
from transformers import BertTokenizer

from src.glclap.data.dataset import LibriSpeechSample, build_librispeech_datasets
from src.glclap.data.gigaspeech_dataset import build_gigaspeech_datasets
from src.glclap.data.subtext import sample_random_subtext
from src.glclap.models.glclap import GLCLAPBatch


def _pad_audio_waveforms(waveforms: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length mono waveforms and produce an attention mask."""

    squeezed = [waveform.squeeze(0) for waveform in waveforms]
    lengths = torch.tensor([waveform.shape[0] for waveform in squeezed])
    padded = pad_sequence(squeezed, batch_first=True)
    indices = torch.arange(padded.shape[1]).unsqueeze(0)
    attention_mask = (indices < lengths.unsqueeze(1)).long()
    return padded, attention_mask


def _truncate_waveform(waveform: torch.Tensor, max_num_samples: int | None) -> torch.Tensor:
    """Optionally cap waveform length before padding/collation."""

    if max_num_samples is None:
        return waveform
    if waveform.shape[-1] <= max_num_samples:
        return waveform
    return waveform[..., :max_num_samples]


@dataclass(frozen=True)
class RealBatchMetadata:
    """Optional metadata emitted alongside the model-ready GLCLAP batch."""

    sample_ids: list[str]
    transcripts: list[str]
    subtexts: list[str]


@dataclass(frozen=True)
class CollatedGLCLAPBatch:
    """Model batch plus human-readable metadata for debugging."""

    batch: GLCLAPBatch
    metadata: RealBatchMetadata

    def pin_memory(self) -> CollatedGLCLAPBatch:
        return CollatedGLCLAPBatch(
            batch=self.batch.pin_memory(),
            metadata=self.metadata,
        )


class AudioLengthBatchSampler(BatchSampler):
    """Batch sampler that reduces audio padding by grouping similar lengths."""

    def __init__(
        self,
        dataset: Dataset[LibriSpeechSample],
        *,
        batch_size: int,
        bucket_size_multiplier: int = 50,
        shuffle: bool = False,
        seed: int = 13,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if bucket_size_multiplier <= 0:
            raise ValueError("bucket_size_multiplier must be positive.")

        self.dataset = dataset
        self.batch_size = batch_size
        self.bucket_size = max(batch_size, batch_size * bucket_size_multiplier)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._lengths = self._read_audio_lengths(dataset)

    @staticmethod
    def _read_audio_lengths(dataset: Dataset[LibriSpeechSample]) -> list[int]:
        getter = getattr(dataset, "get_audio_num_frames", None)
        if getter is None:
            raise AttributeError(
                "Audio length bucketing requires dataset.get_audio_num_frames(index)."
            )
        return [int(getter(index)) for index in range(len(dataset))]

    def set_epoch(self, epoch: int) -> None:
        """Allow deterministic per-epoch reshuffling when callers need it."""

        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        sorted_indices = sorted(range(len(self._lengths)), key=self._lengths.__getitem__)
        buckets = [
            sorted_indices[start : start + self.bucket_size]
            for start in range(0, len(sorted_indices), self.bucket_size)
        ]

        batches: list[list[int]] = []
        if self.shuffle:
            rng.shuffle(buckets)

        for bucket in buckets:
            bucket_indices = list(bucket)
            if self.shuffle:
                rng.shuffle(bucket_indices)
            batches.extend(
                bucket_indices[start : start + self.batch_size]
                for start in range(0, len(bucket_indices), self.batch_size)
            )

        if self.shuffle:
            rng.shuffle(batches)

        yield from batches

    def __len__(self) -> int:
        return math.ceil(len(self._lengths) / float(self.batch_size))


class DistributedAudioLengthBatchSampler(BatchSampler):
    """Audio-length bucketing with rank partitioning for DDP.

    Each rank gets a disjoint subset of batches with similar-length audio.
    drop_last=True ensures equal batch count across ranks (prevents DDP deadlock).
    """

    def __init__(
        self,
        dataset: Dataset[LibriSpeechSample],
        *,
        batch_size: int,
        rank: int,
        world_size: int,
        bucket_size_multiplier: int = 50,
        shuffle: bool = False,
        seed: int = 13,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if world_size <= 0:
            raise ValueError("world_size must be positive.")

        self.dataset = dataset
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.bucket_size = max(batch_size, batch_size * bucket_size_multiplier)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._lengths = AudioLengthBatchSampler._read_audio_lengths(dataset)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        sorted_indices = sorted(range(len(self._lengths)), key=self._lengths.__getitem__)
        buckets = [
            sorted_indices[start : start + self.bucket_size]
            for start in range(0, len(sorted_indices), self.bucket_size)
        ]

        all_batches: list[list[int]] = []
        if self.shuffle:
            rng.shuffle(buckets)

        for bucket in buckets:
            bucket_indices = list(bucket)
            if self.shuffle:
                rng.shuffle(bucket_indices)
            all_batches.extend(
                bucket_indices[start : start + self.batch_size]
                for start in range(0, len(bucket_indices), self.batch_size)
                if len(bucket_indices[start : start + self.batch_size]) == self.batch_size
            )

        if self.shuffle:
            rng.shuffle(all_batches)

        # Truncate so total is divisible by world_size, then partition
        batches_per_rank = len(all_batches) // self.world_size
        usable = batches_per_rank * self.world_size
        all_batches = all_batches[:usable]
        rank_batches = all_batches[self.rank :: self.world_size]
        yield from rank_batches

    def __len__(self) -> int:
        total_full_batches = len(self._lengths) // self.batch_size
        return total_full_batches // self.world_size


class GLCLAPCollator:
    """Collate LibriSpeech samples into model-ready GLCLAP batches."""

    def __init__(
        self,
        *,
        text_encoder_name: str,
        subtext_min_words: int,
        subtext_max_words: int,
        max_audio_seconds: float | None = None,
        sample_rate: int = 16000,
        local_files_only: bool = True,
    ) -> None:
        self.tokenizer = BertTokenizer.from_pretrained(
            text_encoder_name,
            local_files_only=local_files_only,
        )
        self.subtext_min_words = subtext_min_words
        self.subtext_max_words = subtext_max_words
        self.max_audio_seconds = max_audio_seconds
        self.sample_rate = sample_rate

    def __call__(self, samples: Sequence[LibriSpeechSample]) -> CollatedGLCLAPBatch:
        if not samples:
            raise ValueError("Cannot collate an empty batch.")

        transcripts = [sample.transcript for sample in samples]
        subtexts = [
            sample_random_subtext(
                sample.transcript,
                min_words=self.subtext_min_words,
                max_words=self.subtext_max_words,
            ).text
            for sample in samples
        ]

        full_text = self.tokenizer(
            transcripts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        subtext = self.tokenizer(
            subtexts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        max_num_samples = None
        if self.max_audio_seconds is not None:
            max_num_samples = int(self.sample_rate * self.max_audio_seconds)
        audio_input_values, audio_attention_mask = _pad_audio_waveforms(
            [_truncate_waveform(sample.waveform, max_num_samples) for sample in samples]
        )

        batch = GLCLAPBatch(
            audio_input_values=audio_input_values,
            full_text_input_ids=full_text["input_ids"],
            subtext_input_ids=subtext["input_ids"],
            audio_attention_mask=audio_attention_mask,
            full_text_attention_mask=full_text.get("attention_mask"),
            subtext_attention_mask=subtext.get("attention_mask"),
        )
        metadata = RealBatchMetadata(
            sample_ids=[sample.sample_id for sample in samples],
            transcripts=transcripts,
            subtexts=subtexts,
        )
        return CollatedGLCLAPBatch(batch=batch, metadata=metadata)


def build_glclap_collator(config: Mapping[str, Any]) -> GLCLAPCollator:
    """Construct the base-MVP LibriSpeech collator from config."""

    model_cfg = config.get("model", {})
    subtext_cfg = config.get("subtext", {})
    data_cfg = config.get("data", {})
    if (
        not isinstance(model_cfg, Mapping)
        or not isinstance(subtext_cfg, Mapping)
        or not isinstance(data_cfg, Mapping)
    ):
        raise TypeError("config model/subtext/data sections must be mappings.")

    training_cfg = config.get("training", {})
    if not isinstance(training_cfg, Mapping):
        raise TypeError("config['training'] must be a mapping.")

    return GLCLAPCollator(
        text_encoder_name=str(model_cfg["text_encoder_name"]),
        subtext_min_words=int(subtext_cfg.get("min_words", 1)),
        subtext_max_words=int(subtext_cfg.get("max_words", 5)),
        max_audio_seconds=(
            None
            if data_cfg.get("max_audio_seconds") is None
            else float(data_cfg["max_audio_seconds"])
        ),
        sample_rate=int(data_cfg.get("sample_rate", 16000)),
        local_files_only=bool(model_cfg.get("local_files_only", True)),
    )


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed + worker_id)


def _build_dataloaders_from_datasets(
    config: Mapping[str, Any],
    datasets: Mapping[str, Dataset[LibriSpeechSample]],
    *,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, DataLoader[CollatedGLCLAPBatch]]:
    training_cfg = config.get("training", {})
    data_cfg = config.get("data", {})
    if not isinstance(training_cfg, Mapping):
        raise TypeError("config['training'] must be a mapping.")
    if not isinstance(data_cfg, Mapping):
        raise TypeError("config['data'] must be a mapping.")

    batch_size = int(training_cfg.get("batch_size", 64))
    num_workers = int(training_cfg.get("num_workers", 0))
    pin_memory = bool(training_cfg.get("pin_memory", False))
    persistent_workers = num_workers > 0
    bucket_by_audio_length = bool(data_cfg.get("bucket_by_audio_length", False))
    bucket_size_multiplier = int(data_cfg.get("bucket_size_multiplier", 50))
    seed = int(training_cfg.get("seed", 13))

    distributed = rank is not None and world_size is not None and world_size > 1

    if distributed and not bucket_by_audio_length:
        raise ValueError(
            "DDP requires bucket_by_audio_length=true for distributed sampling. "
            "Without it, all ranks train on identical data, defeating DDP."
        )

    def _build_loader(
        split_name: str,
        *,
        shuffle: bool,
    ) -> DataLoader[CollatedGLCLAPBatch]:
        dataset = datasets[split_name]
        collator = build_glclap_collator(config)
        if bucket_by_audio_length:
            if distributed:
                sampler = DistributedAudioLengthBatchSampler(
                    dataset,
                    batch_size=batch_size,
                    rank=rank,
                    world_size=world_size,
                    bucket_size_multiplier=bucket_size_multiplier,
                    shuffle=shuffle,
                    seed=seed,
                )
            else:
                sampler = AudioLengthBatchSampler(
                    dataset,
                    batch_size=batch_size,
                    bucket_size_multiplier=bucket_size_multiplier,
                    shuffle=shuffle,
                    seed=seed,
                )
            return DataLoader(
                dataset,
                batch_sampler=sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers,
                collate_fn=collator,
                worker_init_fn=_worker_init_fn,
            )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            collate_fn=collator,
            worker_init_fn=_worker_init_fn,
        )

    return {
        "train": _build_loader("train", shuffle=True),
        "validation": _build_loader("validation", shuffle=False),
        "test": _build_loader("test", shuffle=False),
    }


def build_librispeech_dataloaders(
    config: Mapping[str, Any],
    *,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, DataLoader[CollatedGLCLAPBatch]]:
    """Build train/validation/test dataloaders for base English MVP."""

    datasets = build_librispeech_datasets(config)
    return _build_dataloaders_from_datasets(config, datasets, rank=rank, world_size=world_size)


def build_gigaspeech_dataloaders(
    config: Mapping[str, Any],
    *,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, DataLoader[CollatedGLCLAPBatch]]:
    """Build train/validation/test dataloaders for GigaSpeech XL."""

    datasets = build_gigaspeech_datasets(config)
    return _build_dataloaders_from_datasets(config, datasets, rank=rank, world_size=world_size)
