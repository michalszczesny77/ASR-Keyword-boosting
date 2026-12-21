"""CLI entrypoint for real base-MVP training runs."""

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
from src.glclap.data import build_librispeech_dataloaders
from src.glclap.models.glclap import build_glclap_model, build_model_report
from src.glclap.models.losses import build_glclap_loss
from src.glclap.training.frozen import build_optimizer, build_scheduler, train_for_epochs


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the base English GLCLAP-like MVP.")
    parser.add_argument(
        "--config",
        default="configs/glclap/base/frozen_base_mvp.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Explicit device override, e.g. 'cpu', 'cuda', or 'cuda:0'.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for training.epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional override for training.batch_size.",
    )
    parser.add_argument(
        "--limit-train-batches",
        type=int,
        default=None,
        help="If set, use only the first N training batches per epoch.",
    )
    parser.add_argument(
        "--limit-validation-batches",
        type=int,
        default=None,
        help="If set, use only the first N validation batches per epoch.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Force Hugging Face loading from local cache only.",
    )
    parser.add_argument(
        "--checkpoints-dir",
        default=None,
        help="Optional override for paths.checkpoints_dir.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable checkpointing.resume_from_last for this run.",
    )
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
    if (
        not isinstance(training_cfg, dict)
        or not isinstance(model_cfg, dict)
        or not isinstance(checkpoint_cfg, dict)
        or not isinstance(paths_cfg, dict)
    ):
        raise TypeError(
            "Config sections 'training', 'model', 'checkpointing', and 'paths' must be dictionaries."
        )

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
    """Re-iterable wrapper that truncates a dataloader to the first N batches."""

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
    print(f"Device: {device}")
    print(f"Batch size: {training_cfg.get('batch_size')}")
    print(f"Effective batch size: {training_cfg.get('effective_batch_size')}")
    print(f"Gradient accumulation steps: {training_cfg.get('gradient_accumulation_steps', 1)}")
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

    seed = int(config.get("training", {}).get("seed", 13))
    _seed_everything(seed)

    dataloaders = build_librispeech_dataloaders(config)
    model = build_glclap_model(config)
    loss_module = build_glclap_loss(config)
    optimizer = build_optimizer(config, model=model, loss_module=loss_module)

    batches_per_epoch = len(dataloaders["train"])
    if args.limit_train_batches is not None:
        batches_per_epoch = min(batches_per_epoch, args.limit_train_batches)
    accum_steps = int(config.get("training", {}).get("gradient_accumulation_steps", 1))
    optimizer_steps_per_epoch = math.ceil(batches_per_epoch / accum_steps)
    scheduler = build_scheduler(config, optimizer, steps_per_epoch=optimizer_steps_per_epoch)

    device = _select_device(args.device)
    model = model.to(device)
    loss_module = loss_module.to(device)

    model_report = build_model_report(model)
    _print_run_header(config=config, device=device, model_report=model_report)

    train_loader = _LimitedLoader(dataloaders["train"], args.limit_train_batches)
    validation_loader = _LimitedLoader(dataloaders["validation"], args.limit_validation_batches)

    checkpoints_dir = Path(config["paths"]["checkpoints_dir"])
    git_commit_hash = _resolve_git_commit_hash()

    run_output = train_for_epochs(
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
    )

    print("Training finished.")
    print(f"Last epoch: {run_output.state.current_epoch}")
    print(f"Best validation loss: {run_output.state.best_validation_loss:.6f}")
    print(f"Checkpoints saved under: {checkpoints_dir}")
    if run_output.history:
        last_metrics = run_output.history[-1]
        peak_vram_text = (
            f"{last_metrics.peak_vram_gb:.2f}" if last_metrics.peak_vram_gb is not None else "n/a"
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


if __name__ == "__main__":
    main()
