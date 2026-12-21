"""Shared checkpoint save/load utilities for frozen and unfrozen training.

Frozen checkpoints store only the projection-heads state; unfrozen checkpoints
store the full model state including encoder weights. Both use atomic writes
(tempfile + os.replace) so checkpoint files on lustre never appear half-written.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import torch
    from torch.optim import Optimizer
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    Optimizer = None  # type: ignore[assignment]

from src.glclap.models.glclap import GLCLAPModel
from src.glclap.models.losses import GLCLAPLoss


def _require_torch() -> None:
    if torch is None:
        raise ImportError("torch is required to use checkpoint utilities.")


@dataclass(frozen=True)
class TrainingState:
    """State required to continue or summarize a training run."""

    current_epoch: int
    best_validation_loss: float
    epochs_without_improvement: int


def training_state_dict(state: TrainingState) -> dict[str, float | int]:
    return {
        "current_epoch": state.current_epoch,
        "best_validation_loss": state.best_validation_loss,
        "epochs_without_improvement": state.epochs_without_improvement,
    }


def training_state_from_payload(payload: Mapping[str, Any]) -> TrainingState:
    state = payload["training_state"]
    return TrainingState(
        current_epoch=int(state["current_epoch"]),
        best_validation_loss=float(state["best_validation_loss"]),
        epochs_without_improvement=int(state["epochs_without_improvement"]),
    )


def atomic_torch_save(payload: Mapping[str, Any], checkpoint_path: str | Path) -> None:
    """Write a torch payload atomically (tempfile + os.replace)."""

    _require_torch()
    checkpoint_file = Path(checkpoint_path)
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)

    tmp_fd, tmp_path = tempfile.mkstemp(dir=str(checkpoint_file.parent), suffix=".tmp")
    os.close(tmp_fd)
    try:
        torch.save(dict(payload), tmp_path)
        os.replace(tmp_path, checkpoint_file)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def save_frozen_checkpoint(
    *,
    checkpoint_path: str | Path,
    model: GLCLAPModel,
    loss_module: GLCLAPLoss,
    optimizer: Optimizer,
    state: TrainingState,
    config: Mapping[str, Any],
    metrics: Any | None = None,
    git_commit_hash: str | None = None,
    scheduler: Any | None = None,
) -> None:
    """Save a resumable frozen-training checkpoint (projection heads only)."""

    _require_torch()
    payload: dict[str, Any] = {
        "projection_heads_state_dict": model.projection_heads.state_dict(),
        "loss_state_dict": loss_module.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_state": training_state_dict(state),
        "config": dict(config),
        "git_commit_hash": git_commit_hash,
    }
    if metrics is not None:
        payload["metrics"] = metrics.__dict__
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()

    atomic_torch_save(payload, checkpoint_path)


def load_frozen_checkpoint(
    *,
    checkpoint_path: str | Path,
    model: GLCLAPModel,
    loss_module: GLCLAPLoss,
    optimizer: Optimizer,
    map_location: Any | None = None,
    scheduler: Any | None = None,
) -> TrainingState:
    """Restore model, loss, optimizer, and state from a frozen checkpoint."""

    _require_torch()
    payload = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
    if "projection_heads_state_dict" in payload:
        model.projection_heads.load_state_dict(payload["projection_heads_state_dict"])
    else:
        model.load_state_dict(payload["model_state_dict"])
    loss_module.load_state_dict(payload["loss_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])

    return training_state_from_payload(payload)


def save_unfrozen_checkpoint(
    *,
    checkpoint_path: str | Path,
    model: GLCLAPModel,
    loss_module: GLCLAPLoss,
    optimizer: Optimizer,
    state: TrainingState,
    config: Mapping[str, Any],
    metrics: Any | None = None,
    git_commit_hash: str | None = None,
    scheduler: Any | None = None,
) -> None:
    """Save full model checkpoint including encoder weights."""

    _require_torch()
    save_optimizer = bool(config.get("checkpointing", {}).get("save_optimizer_state", False))

    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "loss_state_dict": loss_module.state_dict(),
        "training_state": training_state_dict(state),
        "config": dict(config),
        "git_commit_hash": git_commit_hash,
        "training_mode": "unfrozen",
    }
    if save_optimizer:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if metrics is not None:
        payload["metrics"] = metrics.__dict__
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()

    atomic_torch_save(payload, checkpoint_path)


def load_unfrozen_checkpoint(
    *,
    checkpoint_path: str | Path,
    model: GLCLAPModel,
    loss_module: GLCLAPLoss,
    optimizer: Optimizer,
    map_location: Any | None = None,
    scheduler: Any | None = None,
) -> TrainingState:
    """Restore full model (including encoders) from unfrozen checkpoint."""

    _require_torch()
    payload = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    loss_module.load_state_dict(payload["loss_state_dict"])
    if "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])

    return training_state_from_payload(payload)
