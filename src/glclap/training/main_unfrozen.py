"""CLI entrypoint for unfrozen encoder finetuning runs."""

from __future__ import annotations

import argparse
import math
import os
import random
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.common.config import load_config
from src.glclap.data import (
    build_gigaspeech_dataloaders,
    build_librispeech_dataloaders,
)
from src.glclap.models.glclap import build_glclap_model, build_model_report
from src.glclap.models.losses import build_glclap_loss
from src.glclap.training.distributed import (
    cleanup_distributed,
    is_main_process,
    setup_distributed,
)
from src.glclap.training.frozen import build_scheduler
from src.glclap.training.unfrozen import (
    build_unfrozen_optimizer,
    train_for_unfrozen_epochs,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GLCLAP with unfrozen encoders.")
    parser.add_argument(
        "--config",
        default="configs/glclap/base/unfrozen_base_mvp.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--limit-train-batches", type=int, default=None)
    parser.add_argument("--limit-validation-batches", type=int, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--checkpoints-dir", default=None)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def _select_device(explicit_device: str | None) -> str:
    if explicit_device:
        return explicit_device
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _resolve_git_commit_hash() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    training_cfg = config.setdefault("training", {})
    model_cfg = config.setdefault("model", {})
    checkpoint_cfg = config.setdefault("checkpointing", {})
    paths_cfg = config.setdefault("paths", {})

    if args.epochs is not None:
        training_cfg["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        training_cfg["batch_size"] = int(args.batch_size)
    if args.local_files_only:
        model_cfg["local_files_only"] = True
    if args.checkpoints_dir is not None:
        paths_cfg["checkpoints_dir"] = args.checkpoints_dir
    if args.no_resume:
        checkpoint_cfg["resume_from_last"] = False

    return config


class _LimitedLoader:
    def __init__(self, base_loader: Any, limit_batches: int | None) -> None:
        self.base_loader = base_loader
        self.limit_batches = limit_batches

    def __iter__(self):
        if self.limit_batches is None:
            yield from self.base_loader
            return
        for index, batch in enumerate(self.base_loader):
            if index >= self.limit_batches:
                break
            yield batch


def _print_run_header(
    *,
    config: Mapping[str, Any],
    device: str,
    model_report: Mapping[str, Mapping[str, int]],
) -> None:
    project_cfg = config.get("project", {})
    training_cfg = config.get("training", {})
    data_cfg = config.get("data", {})
    paths_cfg = config.get("paths", {})
    print(f"Project: {project_cfg.get('name', 'unknown')}")
    print(f"Stage: {project_cfg.get('stage', 'unknown')}")
    print("Training mode: UNFROZEN (encoder finetuning)")
    print(f"Device: {device}")
    print(f"Batch size: {training_cfg.get('batch_size')}")
    print(f"Effective batch size: {training_cfg.get('effective_batch_size')}")
    print(f"Gradient accumulation steps: {training_cfg.get('gradient_accumulation_steps', 1)}")
    print(f"Encoder LR: {training_cfg.get('encoder_lr')}")
    print(f"Projection LR: {training_cfg.get('learning_rate')}")
    if data_cfg.get("max_audio_seconds") is not None:
        print(f"Max audio seconds: {data_cfg.get('max_audio_seconds')}")
    print(f"Epochs: {training_cfg.get('epochs')}")
    print(f"Checkpoint dir: {paths_cfg.get('checkpoints_dir')}")
    print("Model parameter report:")
    for module_name, counts in model_report.items():
        trainable = counts.get("trainable", 0)
        frozen = counts.get("frozen", 0)
        total = counts.get("total", 0)
        print(f"  - {module_name}: trainable={trainable}, frozen={frozen}, total={total}")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = _parse_args()
    config = load_config(args.config)
    config = _apply_cli_overrides(config, args)
    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"

    dist_ctx = setup_distributed()
    distributed = dist_ctx is not None

    seed = int(config.get("training", {}).get("seed", 13))
    _seed_everything(seed)

    rank = dist_ctx.rank if distributed else None
    world_size = dist_ctx.world_size if distributed else None
    dataset_name = str(config.get("data", {}).get("dataset", "librispeech")).lower()
    if dataset_name == "gigaspeech":
        dataloaders = build_gigaspeech_dataloaders(config, rank=rank, world_size=world_size)
    elif dataset_name == "librispeech":
        dataloaders = build_librispeech_dataloaders(config, rank=rank, world_size=world_size)
    else:
        raise ValueError(
            f"Unknown data.dataset {dataset_name!r}. Supported: librispeech, gigaspeech."
        )

    model = build_glclap_model(config)
    loss_module = build_glclap_loss(config)
    optimizer = build_unfrozen_optimizer(config, model=model, loss_module=loss_module)

    batches_per_epoch = len(dataloaders["train"])
    if args.limit_train_batches is not None:
        batches_per_epoch = min(batches_per_epoch, args.limit_train_batches)
    accum_steps = int(config.get("training", {}).get("gradient_accumulation_steps", 1))
    if distributed and accum_steps > 1:
        raise ValueError(
            "gradient_accumulation_steps > 1 with DDP requires model.no_sync() "
            "which is not implemented. Use gradient_accumulation_steps=1 with DDP."
        )
    optimizer_steps_per_epoch = math.ceil(batches_per_epoch / accum_steps)
    scheduler = build_scheduler(config, optimizer, steps_per_epoch=optimizer_steps_per_epoch)

    if distributed:
        device = f"cuda:{dist_ctx.local_rank}"
    else:
        device = _select_device(args.device)
    model = model.to(device)
    loss_module = loss_module.to(device)

    if distributed:
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = DDP(model, device_ids=[dist_ctx.local_rank], find_unused_parameters=True)
        # loss_module is NOT wrapped in DDP - it has only 1 scalar parameter
        # (log_temperature). All ranks compute identical loss after all_gather,
        # so temperature gradients are identical and don't need DDP sync.

    if is_main_process():
        raw_model = model.module if distributed else model
        model_report = build_model_report(raw_model)
        _print_run_header(config=config, device=device, model_report=model_report)
        if distributed:
            print(f"DDP: {world_size} GPUs, rank {rank}")

    train_loader = _LimitedLoader(dataloaders["train"], args.limit_train_batches)
    validation_loader = _LimitedLoader(dataloaders["validation"], args.limit_validation_batches)

    checkpoints_dir = Path(config["paths"]["checkpoints_dir"])
    git_commit_hash = _resolve_git_commit_hash()

    try:
        run_output = train_for_unfrozen_epochs(
            config=config,
            model=model,
            loss_module=loss_module,
            optimizer=optimizer,
            train_batches=train_loader,
            validation_batches=validation_loader,
            checkpoints_dir=checkpoints_dir,
            device=device,
            git_commit_hash=git_commit_hash,
            scheduler=scheduler,
            sync_distributed=distributed,
        )

        if is_main_process():
            print("Training finished.")
            print(f"Last epoch: {run_output.state.current_epoch}")
            print(f"Best validation loss: {run_output.state.best_validation_loss:.6f}")
            print(f"Checkpoints saved under: {checkpoints_dir}")
            if run_output.history:
                last_metrics = run_output.history[-1]
                peak_vram_text = (
                    f"{last_metrics.peak_vram_gb:.2f}"
                    if last_metrics.peak_vram_gb is not None
                    else "n/a"
                )
                print(
                    "Last epoch metrics: "
                    f"train_total={last_metrics.train_total_loss:.6f}, "
                    f"val_total={last_metrics.validation_total_loss:.6f}, "
                    f"train_global={last_metrics.train_global_loss:.6f}, "
                    f"train_local={last_metrics.train_local_loss:.6f}, "
                    f"val_global={last_metrics.validation_global_loss:.6f}, "
                    f"val_local={last_metrics.validation_local_loss:.6f}"
                )
                print(
                    "Operational metrics: "
                    f"train_epoch_seconds={last_metrics.train_epoch_seconds:.2f}, "
                    f"validation_epoch_seconds={last_metrics.validation_epoch_seconds:.2f}, "
                    f"train_batch_mean_seconds={last_metrics.train_batch_mean_seconds:.2f}, "
                    f"train_batch_max_seconds={last_metrics.train_batch_max_seconds:.2f}, "
                    f"train_audio_mean_seconds={last_metrics.train_audio_mean_seconds:.2f}, "
                    f"train_audio_max_seconds={last_metrics.train_audio_max_seconds:.2f}, "
                    f"optimizer_steps={last_metrics.optimizer_steps}, "
                    f"peak_vram_gb={peak_vram_text}"
                )
    finally:
        if distributed:
            cleanup_distributed()


if __name__ == "__main__":
    main()
