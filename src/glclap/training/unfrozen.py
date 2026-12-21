"""Training utilities for unfrozen encoder finetuning.

Differences from frozen training (frozen.py):
- Encoder parameters are trainable with a separate (lower) learning rate
- Checkpoints save full model state including encoder weights
- Optimizer has 3 param groups: encoders, projections, temperature
- Epoch loop uses unfrozen save/load (train_for_unfrozen_epochs)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

try:
    import torch
    from torch.optim import AdamW, Optimizer
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    AdamW = None  # type: ignore[assignment]
    Optimizer = None  # type: ignore[assignment]

from src.glclap.models.glclap import GLCLAPBatch, GLCLAPModel
from src.glclap.models.losses import GLCLAPLoss
from src.glclap.training.batch_utils import (
    get_learning_rate as _get_learning_rate,
)
from src.glclap.training.batch_utils import (
    set_epoch_if_possible as _set_epoch_if_possible,
)
from src.glclap.training.checkpoint_utils import (
    TrainingState,
    load_unfrozen_checkpoint,
    save_unfrozen_checkpoint,
)
from src.glclap.training.distributed import barrier, is_main_process
from src.glclap.training.frozen import (
    EpochMetrics,
    TrainingRunOutput,
    _require_runtime_dependencies,
    run_training_epoch,
    run_validation_epoch,
)


def build_unfrozen_optimizer(
    config: Mapping[str, Any],
    *,
    model: GLCLAPModel,
    loss_module: GLCLAPLoss,
) -> Optimizer:
    """Build AdamW with separate param groups for encoders, projections, and temperature."""

    _require_runtime_dependencies()
    training_cfg = config.get("training", {})
    if not isinstance(training_cfg, Mapping):
        raise TypeError("config['training'] must be a mapping.")

    learning_rate = float(training_cfg.get("learning_rate", 5e-4))
    encoder_lr = float(training_cfg.get("encoder_lr", 1e-5))
    weight_decay = float(training_cfg.get("weight_decay", 0.01))

    encoder_params = list(model.audio_encoder.parameters()) + list(model.text_encoder.parameters())
    projection_params = list(model.projection_heads.parameters())
    temperature_params = [p for p in loss_module.parameters() if p.requires_grad]

    param_groups = []
    if encoder_params:
        param_groups.append(
            {
                "params": encoder_params,
                "lr": encoder_lr,
                "weight_decay": weight_decay,
            }
        )
    if projection_params:
        param_groups.append(
            {
                "params": projection_params,
                "lr": learning_rate,
                "weight_decay": weight_decay,
            }
        )
    if temperature_params:
        param_groups.append(
            {
                "params": temperature_params,
                "lr": learning_rate,
                "weight_decay": 0.0,
            }
        )

    return AdamW(param_groups, lr=learning_rate)


def _unwrap_ddp(module: torch.nn.Module) -> torch.nn.Module:
    """Extract the underlying module from DDP wrapper, or return as-is."""
    try:
        from torch.nn.parallel import DistributedDataParallel

        if isinstance(module, DistributedDataParallel):
            return module.module
    except ImportError:
        pass
    return module


def train_for_unfrozen_epochs(
    *,
    config: Mapping[str, Any],
    model,
    loss_module,
    optimizer: Optimizer,
    train_batches: Iterable[GLCLAPBatch],
    validation_batches: Iterable[GLCLAPBatch],
    checkpoints_dir: str | Path,
    device: torch.device | str | None = None,
    git_commit_hash: str | None = None,
    scheduler=None,
    sync_distributed: bool = False,
) -> TrainingRunOutput:
    """Unfrozen epoch loop - saves full model state. DDP-aware when sync_distributed=True."""

    _require_runtime_dependencies()
    training_cfg = config.get("training", {})
    checkpoint_cfg = config.get("checkpointing", {})

    max_epochs = int(training_cfg.get("epochs", 20))
    gradient_clip_norm = training_cfg.get("gradient_clip_norm", None)
    gradient_clip_norm = None if gradient_clip_norm is None else float(gradient_clip_norm)

    early_stopping_cfg = training_cfg.get("early_stopping", {})
    early_stopping_enabled = bool(early_stopping_cfg.get("enabled", True))
    patience_epochs = int(early_stopping_cfg.get("patience_epochs", 5))
    min_delta = float(early_stopping_cfg.get("min_delta", 1e-4))

    checkpoint_root = Path(checkpoints_dir)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    last_checkpoint_path = checkpoint_root / "last.pt"
    best_checkpoint_path = checkpoint_root / "best.pt"

    raw_model = _unwrap_ddp(model)
    raw_loss = _unwrap_ddp(loss_module)

    state = TrainingState(
        current_epoch=0,
        best_validation_loss=float("inf"),
        epochs_without_improvement=0,
    )
    history: list[EpochMetrics] = []

    if bool(checkpoint_cfg.get("resume_from_last", True)) and last_checkpoint_path.exists():
        state = load_unfrozen_checkpoint(
            checkpoint_path=last_checkpoint_path,
            model=raw_model,
            loss_module=raw_loss,
            optimizer=optimizer,
            map_location=device,
            scheduler=scheduler,
        )

    for epoch in range(state.current_epoch + 1, max_epochs + 1):
        _set_epoch_if_possible(train_batches, epoch)
        train_summary = run_training_epoch(
            config=config,
            model=model,
            loss_module=loss_module,
            optimizer=optimizer,
            train_batches=train_batches,
            device=device,
            gradient_clip_norm=gradient_clip_norm,
            scheduler=scheduler,
            verbose=is_main_process(),
        )
        validation_summary = run_validation_epoch(
            config=config,
            model=model,
            loss_module=loss_module,
            validation_batches=validation_batches,
            device=device,
            sync_distributed=sync_distributed,
        )
        metrics = EpochMetrics(
            train_global_loss=train_summary.global_loss,
            train_local_loss=train_summary.local_loss,
            train_total_loss=train_summary.total_loss,
            validation_global_loss=validation_summary.global_loss,
            validation_local_loss=validation_summary.local_loss,
            validation_total_loss=validation_summary.total_loss,
            learning_rate=_get_learning_rate(optimizer),
            train_epoch_seconds=train_summary.epoch_seconds,
            validation_epoch_seconds=validation_summary.epoch_seconds,
            train_batch_mean_seconds=train_summary.batch_mean_seconds,
            train_batch_max_seconds=train_summary.batch_max_seconds,
            train_audio_mean_seconds=train_summary.audio_mean_seconds,
            train_audio_max_seconds=train_summary.audio_max_seconds,
            peak_vram_gb=train_summary.peak_vram_gb,
            optimizer_steps=train_summary.optimizer_steps,
        )
        history.append(metrics)

        if is_main_process():
            vram_str = f" vram={metrics.peak_vram_gb:.1f}GB" if metrics.peak_vram_gb else ""
            group_lrs = [f"{g['lr']:.2e}" for g in optimizer.param_groups]
            lr_str = "/".join(group_lrs) if len(group_lrs) > 1 else group_lrs[0]
            print(
                f"[Epoch {epoch}/{max_epochs}] "
                f"train_loss={train_summary.total_loss:.4f} "
                f"val_loss={validation_summary.total_loss:.4f} "
                f"lr(enc/proj/temp)={lr_str} "
                f"train={train_summary.epoch_seconds:.1f}s "
                f"val={validation_summary.epoch_seconds:.1f}s"
                f"{vram_str}",
                flush=True,
            )

        improved = validation_summary.total_loss < state.best_validation_loss - min_delta
        state = TrainingState(
            current_epoch=epoch,
            best_validation_loss=(
                validation_summary.total_loss if improved else state.best_validation_loss
            ),
            epochs_without_improvement=0 if improved else state.epochs_without_improvement + 1,
        )

        if is_main_process():
            save_kwargs = dict(
                model=raw_model,
                loss_module=raw_loss,
                optimizer=optimizer,
                state=state,
                config=config,
                metrics=metrics,
                git_commit_hash=git_commit_hash,
                scheduler=scheduler,
            )
            if bool(checkpoint_cfg.get("save_every_epoch", True)):
                save_unfrozen_checkpoint(
                    checkpoint_path=checkpoint_root / f"epoch_{epoch:03d}.pt",
                    **save_kwargs,
                )
            if bool(checkpoint_cfg.get("save_last", True)):
                save_unfrozen_checkpoint(
                    checkpoint_path=last_checkpoint_path,
                    **save_kwargs,
                )
            if improved and bool(checkpoint_cfg.get("save_best", True)):
                save_unfrozen_checkpoint(
                    checkpoint_path=best_checkpoint_path,
                    **save_kwargs,
                )
        if sync_distributed:
            barrier()

        if early_stopping_enabled and state.epochs_without_improvement >= patience_epochs:
            break

    return TrainingRunOutput(state=state, history=history)
