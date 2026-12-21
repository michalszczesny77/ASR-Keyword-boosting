"""Shared batch utilities for frozen and unfrozen training loops."""

from __future__ import annotations

from typing import Any

try:
    import torch
    from torch.optim import Optimizer
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    Optimizer = None  # type: ignore[assignment]

from src.glclap.models.glclap import GLCLAPBatch


def _require_torch() -> None:
    if torch is None:
        raise ImportError("torch is required to use training utilities.")


def set_epoch_if_possible(batches: Any, epoch: int) -> None:
    """Notify batch sampler of the current epoch for per-epoch reshuffling."""

    loader = getattr(batches, "base_loader", batches)
    sampler = getattr(loader, "batch_sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)


def extract_glclap_batch(batch: Any) -> GLCLAPBatch:
    """Accept either a raw model batch or a collated wrapper with `.batch`."""

    if isinstance(batch, GLCLAPBatch):
        return batch
    inner_batch = getattr(batch, "batch", None)
    if isinstance(inner_batch, GLCLAPBatch):
        return inner_batch
    raise TypeError("Expected GLCLAPBatch or an object exposing `.batch: GLCLAPBatch`.")


def move_batch_to_device(batch: GLCLAPBatch, device: torch.device | str) -> GLCLAPBatch:
    """Move all available batch tensors onto a target device."""

    _require_torch()
    batch = extract_glclap_batch(batch)

    def _move(tensor):
        if tensor is None:
            return None
        return tensor.to(device, non_blocking=True)

    return GLCLAPBatch(
        audio_input_values=_move(batch.audio_input_values),
        full_text_input_ids=_move(batch.full_text_input_ids),
        subtext_input_ids=_move(batch.subtext_input_ids),
        audio_attention_mask=_move(batch.audio_attention_mask),
        full_text_attention_mask=_move(batch.full_text_attention_mask),
        subtext_attention_mask=_move(batch.subtext_attention_mask),
    )


def get_learning_rate(optimizer: Optimizer) -> float:
    """Return the first param group's current learning rate."""

    return float(optimizer.param_groups[0]["lr"])
