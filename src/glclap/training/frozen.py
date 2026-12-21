"""Frozen-encoder training loop for the base GLCLAP-like MVP.

Shared helpers live in:
  - src.glclap.training.batch_utils    (batch movement, sampler epoch hook, LR readout)
  - src.glclap.training.checkpoint_utils (atomic save/load, TrainingState)
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import torch
    from torch import nn
    from torch.optim import AdamW, Optimizer
    from torch.optim.lr_scheduler import LambdaLR
except ImportError:  # pragma: no cover - handled explicitly at runtime
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    AdamW = None  # type: ignore[assignment]
    Optimizer = None  # type: ignore[assignment]
    LambdaLR = None  # type: ignore[assignment]

from src.glclap.models.glclap import GLCLAPBatch, GLCLAPForwardOutput, GLCLAPModel
from src.glclap.models.losses import GLCLAPLoss, GLCLAPLossOutput
from src.glclap.training.batch_utils import (
    extract_glclap_batch,
    move_batch_to_device,
)
from src.glclap.training.batch_utils import (
    get_learning_rate as _get_learning_rate,
)
from src.glclap.training.batch_utils import (
    set_epoch_if_possible as _set_epoch_if_possible,
)
from src.glclap.training.checkpoint_utils import (
    TrainingState,
)
from src.glclap.training.checkpoint_utils import (
    load_frozen_checkpoint as load_checkpoint,
)
from src.glclap.training.checkpoint_utils import (
    save_frozen_checkpoint as save_checkpoint,
)


def _require_runtime_dependencies() -> None:
    if torch is None or nn is None or AdamW is None or Optimizer is None:
        raise ImportError("torch is required to use training utilities.")


@dataclass(frozen=True)
class TrainStepOutput:
    """Outputs from a single train step for quick inspection."""

    loss_output: GLCLAPLossOutput
    forward_output: GLCLAPForwardOutput


@dataclass(frozen=True)
class EpochMetrics:
    """Averaged metrics collected over one training epoch."""

    train_global_loss: float
    train_local_loss: float
    train_total_loss: float
    validation_global_loss: float
    validation_local_loss: float
    validation_total_loss: float
    learning_rate: float
    train_epoch_seconds: float
    validation_epoch_seconds: float
    train_batch_mean_seconds: float
    train_batch_max_seconds: float
    train_audio_mean_seconds: float
    train_audio_max_seconds: float
    peak_vram_gb: float | None
    optimizer_steps: int


@dataclass(frozen=True)
class TrainingRunOutput:
    """Result of a full training run."""

    state: TrainingState
    history: list[EpochMetrics]


@dataclass(frozen=True)
class TrainingEpochSummary:
    """Training losses and operational telemetry for one epoch."""

    global_loss: float
    local_loss: float
    total_loss: float
    epoch_seconds: float
    batch_mean_seconds: float
    batch_max_seconds: float
    audio_mean_seconds: float
    audio_max_seconds: float
    peak_vram_gb: float | None
    optimizer_steps: int


@dataclass(frozen=True)
class ValidationEpochSummary:
    """Validation losses and elapsed time for one epoch."""

    global_loss: float
    local_loss: float
    total_loss: float
    epoch_seconds: float


def build_optimizer(
    config: Mapping[str, Any],
    *,
    model: GLCLAPModel,
    loss_module: GLCLAPLoss,
) -> Optimizer:
    """Build the base-MVP AdamW optimizer over trainable parameters only."""

    _require_runtime_dependencies()
    training_cfg = config.get("training", {})
    if not isinstance(training_cfg, Mapping):
        raise TypeError("config['training'] must be a mapping.")

    learning_rate = float(training_cfg.get("learning_rate", 5.0e-4))
    weight_decay = float(training_cfg.get("weight_decay", 0.01))

    projection_params = [p for p in model.parameters() if p.requires_grad]
    temperature_params = [p for p in loss_module.parameters() if p.requires_grad]

    param_groups = []
    if projection_params:
        param_groups.append({"params": projection_params, "weight_decay": weight_decay})
    if temperature_params:
        param_groups.append({"params": temperature_params, "weight_decay": 0.0})

    return AdamW(param_groups, lr=learning_rate)


def build_scheduler(
    config: Mapping[str, Any],
    optimizer: Optimizer,
    steps_per_epoch: int,
) -> LambdaLR | None:
    training_cfg = config.get("training", {})
    scheduler_type = training_cfg.get("scheduler", None)
    if scheduler_type != "cosine":
        return None
    warmup_steps = int(training_cfg.get("warmup_steps", 0))
    total_epochs = int(training_cfg.get("epochs", 20))
    total_steps = total_epochs * steps_per_epoch

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def _resolve_autocast_context(
    *,
    config: Mapping[str, Any] | None,
    device: torch.device | str | None,
):
    """Build an autocast context for GPU mixed precision when configured."""

    _require_runtime_dependencies()
    if config is None:
        return nullcontext()

    training_cfg = config.get("training", {})
    if not isinstance(training_cfg, Mapping):
        return nullcontext()

    precision = str(training_cfg.get("precision", "fp32")).lower()
    if precision not in {"bf16", "fp16"}:
        return nullcontext()

    if device is None:
        return nullcontext()

    resolved_device = torch.device(device)
    if resolved_device.type != "cuda":
        return nullcontext()

    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=autocast_dtype)


def _forward_and_compute_loss(
    *,
    config: Mapping[str, Any] | None,
    model: GLCLAPModel,
    loss_module: GLCLAPLoss,
    batch: GLCLAPBatch,
    device: torch.device | str | None = None,
) -> tuple[GLCLAPForwardOutput, GLCLAPLossOutput]:
    """Shared forward path for train and validation."""

    working_batch = batch if device is None else move_batch_to_device(batch, device)
    with _resolve_autocast_context(config=config, device=device):
        forward_output = model(
            audio_input_values=working_batch.audio_input_values,
            full_text_input_ids=working_batch.full_text_input_ids,
            subtext_input_ids=working_batch.subtext_input_ids,
            audio_attention_mask=working_batch.audio_attention_mask,
            full_text_attention_mask=working_batch.full_text_attention_mask,
            subtext_attention_mask=working_batch.subtext_attention_mask,
        )
        loss_output = loss_module(
            audio_pooled_embeddings=forward_output.audio_pooled_embeddings,
            global_text_embeddings=forward_output.global_text_embeddings,
            audio_frame_embeddings=forward_output.audio_frame_embeddings,
            local_text_embeddings=forward_output.local_text_embeddings,
            audio_frame_attention_mask=forward_output.audio_frame_attention_mask,
        )
    return forward_output, loss_output


def run_single_train_step(
    *,
    config: Mapping[str, Any] | None,
    model: GLCLAPModel,
    loss_module: GLCLAPLoss,
    optimizer: Optimizer,
    batch: GLCLAPBatch,
    device: torch.device | str | None = None,
    gradient_clip_norm: float | None = None,
) -> TrainStepOutput:
    """Execute one forward/backward/optimizer step for the base MVP."""

    _require_runtime_dependencies()
    model.train()
    loss_module.train()
    optimizer.zero_grad(set_to_none=True)

    forward_output, loss_output = _forward_and_compute_loss(
        config=config,
        model=model,
        loss_module=loss_module,
        batch=batch,
        device=device,
    )
    loss_output.total_loss.backward()
    if gradient_clip_norm is not None:
        trainable = [
            p for p in list(model.parameters()) + list(loss_module.parameters()) if p.requires_grad
        ]
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=gradient_clip_norm)
    optimizer.step()

    return TrainStepOutput(
        loss_output=loss_output,
        forward_output=forward_output,
    )


def _resolve_gradient_accumulation_steps(config: Mapping[str, Any] | None) -> int:
    """Read gradient accumulation from config with a safe default."""

    if config is None:
        return 1
    training_cfg = config.get("training", {})
    if not isinstance(training_cfg, Mapping):
        return 1
    return max(1, int(training_cfg.get("gradient_accumulation_steps", 1)))


def run_single_validation_step(
    *,
    config: Mapping[str, Any] | None,
    model: GLCLAPModel,
    loss_module: GLCLAPLoss,
    batch: GLCLAPBatch,
    device: torch.device | str | None = None,
) -> TrainStepOutput:
    """Execute one forward pass without optimizer updates."""

    _require_runtime_dependencies()
    model.eval()
    loss_module.eval()
    with torch.no_grad():
        forward_output, loss_output = _forward_and_compute_loss(
            config=config,
            model=model,
            loss_module=loss_module,
            batch=batch,
            device=device,
        )
    return TrainStepOutput(
        loss_output=loss_output,
        forward_output=forward_output,
    )


def _resolve_sample_rate(config: Mapping[str, Any] | None) -> float:
    """Read sample rate from config with a stable default."""

    if config is None:
        return 16000.0
    data_cfg = config.get("data", {})
    if not isinstance(data_cfg, Mapping):
        return 16000.0
    return float(data_cfg.get("sample_rate", 16000))


def _estimate_audio_seconds(batch: GLCLAPBatch, sample_rate: float) -> list[float]:
    """Estimate per-sample audio durations from attention mask or waveform width."""

    if batch.audio_attention_mask is not None:
        lengths = batch.audio_attention_mask.sum(dim=1).tolist()
    else:
        lengths = [batch.audio_input_values.shape[-1]] * int(batch.audio_input_values.shape[0])
    return [float(length) / sample_rate for length in lengths]


def run_training_epoch(
    *,
    config: Mapping[str, Any] | None,
    model: GLCLAPModel,
    loss_module: GLCLAPLoss,
    optimizer: Optimizer,
    train_batches: Iterable[GLCLAPBatch],
    device: torch.device | str | None = None,
    gradient_clip_norm: float | None = None,
    scheduler=None,
    verbose: bool = True,
) -> TrainingEpochSummary:
    """Run one full training epoch and return averaged losses."""

    _require_runtime_dependencies()
    step_outputs: list[tuple[float, float, float]] = []
    accumulation_steps = _resolve_gradient_accumulation_steps(config)
    sample_rate = _resolve_sample_rate(config)
    batch_durations: list[float] = []
    audio_seconds: list[float] = []
    optimizer_steps = 0
    nan_count = 0
    epoch_start = time.perf_counter()
    peak_vram_gb: float | None = None
    resolved_device = torch.device(device) if device is not None else None
    if resolved_device is not None and resolved_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_device)

    model.train()
    loss_module.train()
    optimizer.zero_grad(set_to_none=True)
    micro_steps_in_group = 0
    trainable_params = [
        p for p in list(model.parameters()) + list(loss_module.parameters()) if p.requires_grad
    ]

    log_interval = 50

    for batch_index, batch in enumerate(train_batches, start=1):
        batch_start = time.perf_counter()
        working_batch = extract_glclap_batch(batch)
        audio_seconds.extend(_estimate_audio_seconds(working_batch, sample_rate))
        _forward_output, loss_output = _forward_and_compute_loss(
            config=config,
            model=model,
            loss_module=loss_module,
            batch=working_batch,
            device=device,
        )

        if torch.isnan(loss_output.total_loss) or torch.isinf(loss_output.total_loss):
            nan_count += 1
            if nan_count >= 10:
                raise RuntimeError(f"Aborting: {nan_count} NaN/Inf loss batches in a row.")
            if verbose:
                print(f"  [WARNING] NaN/Inf loss at batch {batch_index}, skipping.", flush=True)
            optimizer.zero_grad(set_to_none=True)
            micro_steps_in_group = 0
            continue
        nan_count = 0

        scaled_total_loss = loss_output.total_loss / float(accumulation_steps)
        scaled_total_loss.backward()
        micro_steps_in_group += 1

        should_step = batch_index % accumulation_steps == 0
        if should_step:
            if gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=gradient_clip_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer_steps += 1
            optimizer.zero_grad(set_to_none=True)
            micro_steps_in_group = 0

        step_outputs.append(
            (
                loss_output.global_loss.item(),
                loss_output.local_loss.item(),
                loss_output.total_loss.item(),
            )
        )
        batch_durations.append(time.perf_counter() - batch_start)

        if verbose and batch_index % log_interval == 0:
            elapsed = time.perf_counter() - epoch_start
            recent_loss = sum(s[2] for s in step_outputs[-log_interval:]) / min(
                log_interval, len(step_outputs)
            )
            avg_batch = sum(batch_durations[-log_interval:]) / min(
                log_interval, len(batch_durations)
            )
            print(
                f"  [batch {batch_index}] loss={recent_loss:.4f} "
                f"avg_step={avg_batch:.2f}s elapsed={elapsed:.0f}s",
                flush=True,
            )

    if micro_steps_in_group > 0:
        scale_correction = float(accumulation_steps) / float(micro_steps_in_group)
        for param in trainable_params:
            if param.grad is not None:
                param.grad.mul_(scale_correction)
        if gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=gradient_clip_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        optimizer_steps += 1
        optimizer.zero_grad(set_to_none=True)

    if resolved_device is not None and resolved_device.type == "cuda":
        peak_vram_gb = float(torch.cuda.max_memory_allocated(resolved_device)) / float(1024**3)

    if not step_outputs:
        return TrainingEpochSummary(
            global_loss=0.0,
            local_loss=0.0,
            total_loss=0.0,
            epoch_seconds=time.perf_counter() - epoch_start,
            batch_mean_seconds=0.0,
            batch_max_seconds=0.0,
            audio_mean_seconds=0.0,
            audio_max_seconds=0.0,
            peak_vram_gb=peak_vram_gb,
            optimizer_steps=0,
        )

    n = float(len(step_outputs))
    train_global_loss = sum(s[0] for s in step_outputs) / n
    train_local_loss = sum(s[1] for s in step_outputs) / n
    train_total_loss = sum(s[2] for s in step_outputs) / n
    epoch_seconds = time.perf_counter() - epoch_start
    batch_mean_seconds = sum(batch_durations) / float(len(batch_durations))
    audio_mean_seconds = sum(audio_seconds) / float(len(audio_seconds))
    return TrainingEpochSummary(
        global_loss=train_global_loss,
        local_loss=train_local_loss,
        total_loss=train_total_loss,
        epoch_seconds=epoch_seconds,
        batch_mean_seconds=batch_mean_seconds,
        batch_max_seconds=max(batch_durations),
        audio_mean_seconds=audio_mean_seconds,
        audio_max_seconds=max(audio_seconds),
        peak_vram_gb=peak_vram_gb,
        optimizer_steps=optimizer_steps,
    )


def run_validation_epoch(
    *,
    config: Mapping[str, Any] | None,
    model: GLCLAPModel,
    loss_module: GLCLAPLoss,
    validation_batches: Iterable[GLCLAPBatch],
    device: torch.device | str | None = None,
    sync_distributed: bool = False,
) -> ValidationEpochSummary:
    """Run one full validation epoch and return averaged losses."""

    _require_runtime_dependencies()
    epoch_start = time.perf_counter()
    step_scalars: list[tuple[float, float, float]] = []
    batch_sizes: list[int] = []
    for batch in validation_batches:
        working_batch = extract_glclap_batch(batch)
        batch_size = working_batch.audio_input_values.shape[0]
        loss_output = run_single_validation_step(
            config=config,
            model=model,
            loss_module=loss_module,
            batch=working_batch,
            device=device,
        ).loss_output
        step_scalars.append(
            (
                loss_output.global_loss.item(),
                loss_output.local_loss.item(),
                loss_output.total_loss.item(),
            )
        )
        batch_sizes.append(batch_size)
    if not step_scalars:
        return ValidationEpochSummary(
            global_loss=0.0,
            local_loss=0.0,
            total_loss=0.0,
            epoch_seconds=time.perf_counter() - epoch_start,
        )
    total_samples = sum(batch_sizes)
    val_global_loss = (
        sum(s[0] * w for s, w in zip(step_scalars, batch_sizes, strict=False)) / total_samples
    )
    val_local_loss = (
        sum(s[1] * w for s, w in zip(step_scalars, batch_sizes, strict=False)) / total_samples
    )
    val_total_loss = (
        sum(s[2] * w for s, w in zip(step_scalars, batch_sizes, strict=False)) / total_samples
    )

    if sync_distributed:
        from src.glclap.training.distributed import reduce_mean

        losses_tensor = torch.tensor(
            [val_global_loss, val_local_loss, val_total_loss],
            device=device if device is not None else "cpu",
        )
        losses_tensor = reduce_mean(losses_tensor)
        val_global_loss = losses_tensor[0].item()
        val_local_loss = losses_tensor[1].item()
        val_total_loss = losses_tensor[2].item()

    return ValidationEpochSummary(
        global_loss=val_global_loss,
        local_loss=val_local_loss,
        total_loss=val_total_loss,
        epoch_seconds=time.perf_counter() - epoch_start,
    )


def train_for_epochs(
    *,
    config: Mapping[str, Any],
    model: GLCLAPModel,
    loss_module: GLCLAPLoss,
    optimizer: Optimizer,
    train_batches: Iterable[GLCLAPBatch],
    validation_batches: Iterable[GLCLAPBatch],
    checkpoints_dir: str | Path,
    device: torch.device | str | None = None,
    git_commit_hash: str | None = None,
    scheduler=None,
) -> TrainingRunOutput:
    """Run the base-MVP epoch loop with validation, checkpointing, and resume."""

    _require_runtime_dependencies()
    training_cfg = config.get("training", {})
    checkpoint_cfg = config.get("checkpointing", {})
    if not isinstance(training_cfg, Mapping) or not isinstance(checkpoint_cfg, Mapping):
        raise TypeError("config training/checkpointing sections must be mappings.")

    max_epochs = int(training_cfg.get("epochs", 20))
    gradient_clip_norm = training_cfg.get("gradient_clip_norm", None)
    gradient_clip_norm = None if gradient_clip_norm is None else float(gradient_clip_norm)

    early_stopping_cfg = training_cfg.get("early_stopping", {})
    if not isinstance(early_stopping_cfg, Mapping):
        raise TypeError("training.early_stopping must be a mapping.")
    early_stopping_enabled = bool(early_stopping_cfg.get("enabled", True))
    patience_epochs = int(early_stopping_cfg.get("patience_epochs", 5))
    min_delta = float(early_stopping_cfg.get("min_delta", 1e-4))

    checkpoint_root = Path(checkpoints_dir)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    last_checkpoint_path = checkpoint_root / "last.pt"
    best_checkpoint_path = checkpoint_root / "best.pt"

    state = TrainingState(
        current_epoch=0,
        best_validation_loss=float("inf"),
        epochs_without_improvement=0,
    )
    history: list[EpochMetrics] = []

    if bool(checkpoint_cfg.get("resume_from_last", True)) and last_checkpoint_path.exists():
        state = load_checkpoint(
            checkpoint_path=last_checkpoint_path,
            model=model,
            loss_module=loss_module,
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
        )
        validation_summary = run_validation_epoch(
            config=config,
            model=model,
            loss_module=loss_module,
            validation_batches=validation_batches,
            device=device,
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

        vram_str = f" vram={metrics.peak_vram_gb:.1f}GB" if metrics.peak_vram_gb else ""
        print(
            f"[Epoch {epoch}/{max_epochs}] "
            f"train_loss={train_summary.total_loss:.4f} "
            f"val_loss={validation_summary.total_loss:.4f} "
            f"lr={metrics.learning_rate:.2e} "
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

        epoch_checkpoint_path = checkpoint_root / f"epoch_{epoch:03d}.pt"
        if bool(checkpoint_cfg.get("save_every_epoch", True)):
            save_checkpoint(
                checkpoint_path=epoch_checkpoint_path,
                model=model,
                loss_module=loss_module,
                optimizer=optimizer,
                state=state,
                config=config,
                metrics=metrics,
                git_commit_hash=git_commit_hash,
                scheduler=scheduler,
            )
        if bool(checkpoint_cfg.get("save_last", True)):
            save_checkpoint(
                checkpoint_path=last_checkpoint_path,
                model=model,
                loss_module=loss_module,
                optimizer=optimizer,
                state=state,
                config=config,
                metrics=metrics,
                git_commit_hash=git_commit_hash,
                scheduler=scheduler,
            )
        if improved and bool(checkpoint_cfg.get("save_best", True)):
            save_checkpoint(
                checkpoint_path=best_checkpoint_path,
                model=model,
                loss_module=loss_module,
                optimizer=optimizer,
                state=state,
                config=config,
                metrics=metrics,
                git_commit_hash=git_commit_hash,
                scheduler=scheduler,
            )

        if early_stopping_enabled and state.epochs_without_improvement >= patience_epochs:
            break

    return TrainingRunOutput(
        state=state,
        history=history,
    )
