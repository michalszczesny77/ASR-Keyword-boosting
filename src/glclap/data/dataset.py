"""LibriSpeech dataset loading utilities for the base English MVP."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
from torch.utils.data import Dataset

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class LibriSpeechSample:
    """Single LibriSpeech item normalized for downstream consumption."""

    sample_id: str
    split: str
    waveform: torch.Tensor
    sample_rate: int
    transcript: str
    raw_transcript: str
    speaker_id: int
    chapter_id: int
    utterance_id: int
    audio_num_frames: int


@dataclass(frozen=True)
class LibriSpeechItem:
    """Indexed LibriSpeech example with an explicit path and transcript."""

    sample_id: str
    split: str
    audio_path: Path
    transcript: str
    speaker_id: int
    chapter_id: int
    utterance_id: int
    audio_num_frames: int


def normalize_transcript(transcript: str) -> str:
    """Normalize LibriSpeech transcript text for base-MVP processing."""

    normalized = transcript.strip().lower()
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized


def _parse_transcript_line(line: str) -> tuple[str, str]:
    """Split one LibriSpeech transcript line into sample id and text."""

    try:
        sample_id, transcript = line.strip().split(" ", maxsplit=1)
    except ValueError as error:
        raise ValueError(f"Malformed LibriSpeech transcript line: {line!r}") from error
    return sample_id, transcript


def _read_flac_num_frames(audio_path: Path) -> int:
    """Read total sample count directly from FLAC STREAMINFO header (26 bytes)."""
    with open(audio_path, "rb") as f:
        header = f.read(26)
    hi = header[21] & 0x0F
    lo = int.from_bytes(header[22:26], "big")
    return (hi << 32) | lo


_TranscriptEntry = tuple[str, str, Path, str, int, int, int]


def _iter_split_entries(split_dir: Path) -> Iterator[_TranscriptEntry]:
    """Parse transcript files in a split (no audio I/O)."""
    for transcript_path in sorted(split_dir.glob("*/*/*.trans.txt")):
        with transcript_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                stripped_line = raw_line.strip()
                if not stripped_line:
                    continue
                sample_id, transcript = _parse_transcript_line(stripped_line)
                audio_path = transcript_path.parent / f"{sample_id}.flac"
                speaker_text, chapter_text, utterance_text = sample_id.split("-")
                yield (
                    sample_id,
                    split_dir.name,
                    audio_path,
                    transcript,
                    int(speaker_text),
                    int(chapter_text),
                    int(utterance_text),
                )


def load_audio_waveform(audio_path: str | Path) -> tuple[torch.Tensor, int]:
    """Load a mono waveform from disk using soundfile instead of torchaudio backends."""

    waveform_array, sample_rate = sf.read(str(audio_path), always_2d=False, dtype="float32")
    waveform = torch.from_numpy(waveform_array).unsqueeze(0)
    return waveform, int(sample_rate)


class CombinedLibriSpeechDataset(Dataset[LibriSpeechSample]):
    """Concatenate multiple LibriSpeech splits behind one dataset interface."""

    def __init__(
        self,
        root: str | Path,
        splits: Sequence[str],
        sample_rate: int = 16000,
    ) -> None:
        if not splits:
            raise ValueError("At least one LibriSpeech split must be provided.")

        self.root = Path(root)
        self.splits = list(splits)
        self.expected_sample_rate = sample_rate
        self._items = self._build_index(self.root, self.splits)

    @staticmethod
    def _cache_path(base_dir: Path, splits: Sequence[str]) -> Path:
        key = "_".join(sorted(splits))
        return base_dir / f".index_cache_{key}.json"

    @staticmethod
    def _save_cache(cache_path: Path, items: list[LibriSpeechItem]) -> None:
        rows = [
            {
                "sample_id": item.sample_id,
                "split": item.split,
                "audio_path": str(item.audio_path),
                "transcript": item.transcript,
                "speaker_id": item.speaker_id,
                "chapter_id": item.chapter_id,
                "utterance_id": item.utterance_id,
                "audio_num_frames": item.audio_num_frames,
            }
            for item in items
        ]
        cache_path.write_text(json.dumps(rows), encoding="utf-8")

    @staticmethod
    def _load_cache(cache_path: Path) -> list[LibriSpeechItem]:
        rows = json.loads(cache_path.read_text(encoding="utf-8"))
        return [
            LibriSpeechItem(
                sample_id=row["sample_id"],
                split=row["split"],
                audio_path=Path(row["audio_path"]),
                transcript=row["transcript"],
                speaker_id=int(row["speaker_id"]),
                chapter_id=int(row["chapter_id"]),
                utterance_id=int(row["utterance_id"]),
                audio_num_frames=int(row["audio_num_frames"]),
            )
            for row in rows
        ]

    @staticmethod
    def _build_index(root: Path, splits: Sequence[str]) -> list[LibriSpeechItem]:
        base_dir = root / "LibriSpeech"
        if not base_dir.exists():
            raise FileNotFoundError(
                f"LibriSpeech root not found at {base_dir}. Expected extracted data under root/LibriSpeech."
            )

        cache_path = CombinedLibriSpeechDataset._cache_path(base_dir, splits)
        if cache_path.exists():
            print("Loading dataset index from cache ...", flush=True)
            cached = CombinedLibriSpeechDataset._load_cache(cache_path)
            print(f"Loaded {len(cached)} samples from cache.", flush=True)
            return cached

        entries: list[_TranscriptEntry] = []
        for split in splits:
            split_dir = base_dir / split
            if not split_dir.exists():
                raise FileNotFoundError(f"LibriSpeech split {split!r} not found at {split_dir}.")
            entries.extend(_iter_split_entries(split_dir))
        print(
            f"Found {len(entries)} transcript entries. Reading FLAC headers (32 threads) ...",
            flush=True,
        )

        audio_paths = [e[2] for e in entries]
        max_workers = min(128, len(audio_paths))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            frames_iter = pool.map(_read_flac_num_frames, audio_paths, chunksize=512)
            num_frames: list[int] = []
            for i, frames in enumerate(frames_iter):
                num_frames.append(frames)
                if (i + 1) % 10000 == 0:
                    print(f"  FLAC headers: {i + 1}/{len(entries)}", flush=True)
        print(f"  FLAC headers: {len(entries)}/{len(entries)} done.", flush=True)

        items = [
            LibriSpeechItem(
                sample_id=e[0],
                split=e[1],
                audio_path=e[2],
                transcript=e[3],
                speaker_id=e[4],
                chapter_id=e[5],
                utterance_id=e[6],
                audio_num_frames=num_frames[i],
            )
            for i, e in enumerate(entries)
        ]

        if not items:
            raise ValueError(f"No LibriSpeech samples found under {base_dir}.")

        try:
            CombinedLibriSpeechDataset._save_cache(cache_path, items)
            print(f"Saved index cache ({len(items)} samples).", flush=True)
        except OSError:
            pass

        return items

    def __len__(self) -> int:
        return len(self._items)

    def get_audio_num_frames(self, index: int) -> int:
        """Return cached audio length without loading the waveform."""

        return self._items[index].audio_num_frames

    def __getitem__(self, index: int) -> LibriSpeechSample:
        item = self._items[index]
        waveform, sample_rate = load_audio_waveform(item.audio_path)

        if sample_rate != self.expected_sample_rate:
            raise ValueError(
                f"Unexpected sample rate {sample_rate} for split {item.split}; "
                f"expected {self.expected_sample_rate}."
            )

        normalized_transcript = normalize_transcript(item.transcript)
        return LibriSpeechSample(
            sample_id=item.sample_id,
            split=item.split,
            waveform=waveform,
            sample_rate=sample_rate,
            transcript=normalized_transcript,
            raw_transcript=item.transcript,
            speaker_id=item.speaker_id,
            chapter_id=item.chapter_id,
            utterance_id=item.utterance_id,
            audio_num_frames=item.audio_num_frames,
        )


class DatasetIndexView(Dataset[LibriSpeechSample]):
    """Simple indexed view over another dataset."""

    def __init__(self, dataset: Dataset[LibriSpeechSample], indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def get_audio_num_frames(self, index: int) -> int:
        """Return cached audio length for the referenced source sample."""

        dataset_index = self.indices[index]
        getter = getattr(self.dataset, "get_audio_num_frames", None)
        if getter is None:
            raise AttributeError("Wrapped dataset does not expose get_audio_num_frames.")
        return int(getter(dataset_index))

    def __getitem__(self, index: int) -> LibriSpeechSample:
        dataset_index = self.indices[index]
        return self.dataset[dataset_index]


def build_train_validation_indices(
    dataset_size: int,
    validation_fraction: float,
    seed: int = 13,
) -> tuple[list[int], list[int]]:
    """Create deterministic train/validation indices for a dataset."""

    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive.")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")

    num_validation = max(1, int(dataset_size * validation_fraction))
    indices = list(range(dataset_size))
    random.Random(seed).shuffle(indices)

    validation_indices = sorted(indices[:num_validation])
    train_indices = sorted(indices[num_validation:])
    return train_indices, validation_indices


def build_librispeech_datasets(config: Mapping[str, Any]) -> dict[str, Dataset[LibriSpeechSample]]:
    """Build base-MVP train/validation/test datasets from a config mapping."""

    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    training_cfg = config.get("training", {})

    data_root = paths_cfg.get("data_root", "data/librispeech")
    sample_rate = int(data_cfg.get("sample_rate", 16000))
    validation_fraction = float(data_cfg.get("validation_fraction", 0.05))
    seed = int(training_cfg.get("seed", 13))

    train_splits = data_cfg.get("train_splits", [])
    test_split = data_cfg.get("test_split", "test-clean")
    if not isinstance(train_splits, Sequence) or isinstance(train_splits, (str, bytes)):
        raise TypeError("data.train_splits must be a sequence of LibriSpeech split names.")

    train_base = CombinedLibriSpeechDataset(
        root=data_root,
        splits=list(train_splits),
        sample_rate=sample_rate,
    )
    train_indices, validation_indices = build_train_validation_indices(
        dataset_size=len(train_base),
        validation_fraction=validation_fraction,
        seed=seed,
    )

    test_dataset = CombinedLibriSpeechDataset(
        root=data_root,
        splits=[str(test_split)],
        sample_rate=sample_rate,
    )

    return {
        "train": DatasetIndexView(train_base, train_indices),
        "validation": DatasetIndexView(train_base, validation_indices),
        "test": test_dataset,
    }
