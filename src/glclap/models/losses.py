"""Contrastive losses for the base GLCLAP-like MVP."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError:  # pragma: no cover - handled explicitly at runtime
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


def _require_runtime_dependencies() -> None:
    if torch is None or F is None or nn is None:
        raise ImportError("torch is required to use loss modules.")


def _is_distributed() -> bool:
    try:
        import torch.distributed as dist

        return dist.is_initialized() and dist.get_world_size() > 1
    except Exception:
        return False


@dataclass(frozen=True)
class GLCLAPLossOutput:
    """Container for global/local/total loss values and diagnostics."""

    global_loss: torch.Tensor
    local_loss: torch.Tensor
    total_loss: torch.Tensor
    temperature: torch.Tensor
    global_logits: torch.Tensor
    local_logits: torch.Tensor


class LearnableTemperature(nn.Module):
    """Learnable contrastive temperature parameter with an upper clamp."""

    def __init__(
        self,
        initial_temperature: float = 0.07,
        max_temperature: float = 100.0,
        min_temperature: float = 0.01,
    ) -> None:
        _require_runtime_dependencies()
        super().__init__()
        if initial_temperature <= 0:
            raise ValueError("initial_temperature must be positive.")
        if max_temperature <= 0:
            raise ValueError("max_temperature must be positive.")
        if min_temperature <= 0:
            raise ValueError("min_temperature must be positive.")

        self.min_temperature = float(min_temperature)
        self.max_temperature = float(max_temperature)
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(float(initial_temperature))))

    def forward(self) -> torch.Tensor:
        clamped_log_t = torch.clamp(
            self.log_temperature,
            min=math.log(self.min_temperature),
            max=math.log(self.max_temperature),
        )
        return torch.exp(clamped_log_t)


def symmetric_contrastive_loss(logits: torch.Tensor) -> torch.Tensor:
    """CLIP-style symmetric contrastive loss over batch-aligned pairs."""

    _require_runtime_dependencies()
    if logits.ndim != 2:
        raise ValueError("Contrastive logits must be a 2D matrix.")
    if logits.shape[0] != logits.shape[1]:
        raise ValueError("Contrastive logits must be square for batch-aligned pairs.")

    targets = torch.arange(logits.shape[0], device=logits.device)
    loss_a_to_t = F.cross_entropy(logits, targets)
    loss_t_to_a = F.cross_entropy(logits.transpose(0, 1), targets)
    return 0.5 * (loss_a_to_t + loss_t_to_a)


def compute_global_logits(
    audio_pooled_embeddings: torch.Tensor,
    global_text_embeddings: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """Compute pooled audio/text similarity logits."""

    return (audio_pooled_embeddings @ global_text_embeddings.transpose(0, 1)) / temperature


def compute_local_logits(
    audio_frame_embeddings: torch.Tensor,
    local_text_embeddings: torch.Tensor,
    temperature: torch.Tensor,
    audio_frame_attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute local logits via max-over-time keyword-to-frame matching."""

    _require_runtime_dependencies()
    if audio_frame_embeddings.ndim != 3:
        raise ValueError("audio_frame_embeddings must have shape [B, T, D].")
    if local_text_embeddings.ndim != 2:
        raise ValueError("local_text_embeddings must have shape [B, D].")

    frame_similarities = torch.einsum(
        "btd,qd->bqt",
        audio_frame_embeddings,
        local_text_embeddings,
    )
    if audio_frame_attention_mask is not None:
        pad_mask = (audio_frame_attention_mask == 0).unsqueeze(1)
        frame_similarities = frame_similarities.masked_fill(pad_mask, float("-inf"))
    return frame_similarities.max(dim=-1).values / temperature


class GLCLAPLoss(nn.Module):
    """Combined global and local contrastive objective for the base MVP."""

    def __init__(
        self,
        learnable_temperature: bool = True,
        initial_temperature: float = 0.07,
        max_temperature: float = 100.0,
        min_temperature: float = 0.01,
        gather_with_grad: bool = False,
    ) -> None:
        _require_runtime_dependencies()
        super().__init__()
        self.learnable_temperature = learnable_temperature
        self.gather_with_grad = gather_with_grad
        self.temperature_module = LearnableTemperature(
            initial_temperature=initial_temperature,
            max_temperature=max_temperature,
            min_temperature=min_temperature,
        )
        if not learnable_temperature:
            self.temperature_module.log_temperature.requires_grad = False

    def forward(
        self,
        *,
        audio_pooled_embeddings: torch.Tensor,
        global_text_embeddings: torch.Tensor,
        audio_frame_embeddings: torch.Tensor,
        local_text_embeddings: torch.Tensor,
        audio_frame_attention_mask: torch.Tensor | None = None,
    ) -> GLCLAPLossOutput:
        if self.gather_with_grad and _is_distributed():
            from src.glclap.training.distributed import (
                gather_embeddings_with_grad,
                gather_frame_embeddings_with_grad,
            )

            audio_pooled_embeddings = gather_embeddings_with_grad(audio_pooled_embeddings)
            global_text_embeddings = gather_embeddings_with_grad(global_text_embeddings)
            local_text_embeddings = gather_embeddings_with_grad(local_text_embeddings)
            audio_frame_embeddings, audio_frame_attention_mask = gather_frame_embeddings_with_grad(
                audio_frame_embeddings, audio_frame_attention_mask
            )

        temperature = self.temperature_module()
        global_logits = compute_global_logits(
            audio_pooled_embeddings=audio_pooled_embeddings,
            global_text_embeddings=global_text_embeddings,
            temperature=temperature,
        )
        local_logits = compute_local_logits(
            audio_frame_embeddings=audio_frame_embeddings,
            local_text_embeddings=local_text_embeddings,
            temperature=temperature,
            audio_frame_attention_mask=audio_frame_attention_mask,
        )
        global_loss = symmetric_contrastive_loss(global_logits)
        local_loss = symmetric_contrastive_loss(local_logits)
        total_loss = global_loss + local_loss

        return GLCLAPLossOutput(
            global_loss=global_loss,
            local_loss=local_loss,
            total_loss=total_loss,
            temperature=temperature,
            global_logits=global_logits,
            local_logits=local_logits,
        )


def build_glclap_loss(config: Mapping[str, Any]) -> GLCLAPLoss:
    """Construct the loss module from config defaults."""

    model_cfg = config.get("model", {})
    if not isinstance(model_cfg, Mapping):
        raise TypeError("config['model'] must be a mapping.")

    training_cfg = config.get("training", {})
    gather_with_grad = bool(training_cfg.get("ddp_gather_with_grad", False))

    return GLCLAPLoss(
        learnable_temperature=bool(model_cfg.get("learnable_temperature", True)),
        initial_temperature=float(model_cfg.get("temperature_init", 0.07)),
        max_temperature=float(model_cfg.get("temperature_max", 100.0)),
        min_temperature=float(model_cfg.get("temperature_min", 0.01)),
        gather_with_grad=gather_with_grad,
    )
