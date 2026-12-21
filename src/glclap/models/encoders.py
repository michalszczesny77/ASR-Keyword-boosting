"""Encoder wrappers for the base GLCLAP-like MVP."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - handled explicitly at runtime
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    from transformers import AutoModel
except ImportError:  # pragma: no cover - handled explicitly at runtime
    AutoModel = None  # type: ignore[assignment]


@dataclass(frozen=True)
class AudioEncoderOutput:
    """Standardized output for the frozen audio encoder."""

    frame_embeddings: torch.Tensor
    pooled_embedding: torch.Tensor
    frame_attention_mask: torch.Tensor | None = None


@dataclass(frozen=True)
class TextEncoderOutput:
    """Standardized output for the frozen text encoder."""

    token_embeddings: torch.Tensor
    pooled_embedding: torch.Tensor


def _require_runtime_dependencies() -> None:
    if torch is None or nn is None:
        raise ImportError("torch is required to use encoder wrappers.")
    if AutoModel is None:
        raise ImportError("transformers is required to use encoder wrappers.")


def freeze_module(module: nn.Module) -> None:
    """Freeze all parameters in a module in-place."""

    for parameter in module.parameters():
        parameter.requires_grad = False


def masked_mean_pool_tokens(
    token_embeddings: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Average token embeddings while ignoring padded positions when available."""

    if attention_mask is None:
        return token_embeddings.mean(dim=1)

    mask = attention_mask.to(device=token_embeddings.device, dtype=token_embeddings.dtype)
    mask = mask.unsqueeze(-1)
    summed_embeddings = (token_embeddings * mask).sum(dim=1)
    token_counts = mask.sum(dim=1).clamp_min(1.0)
    return summed_embeddings / token_counts


def count_parameters(module: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for a module."""

    total = 0
    trainable = 0
    for parameter in module.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }


def format_parameter_report(modules: Mapping[str, nn.Module]) -> dict[str, dict[str, int]]:
    """Build a simple parameter report for one or more named modules."""

    return {name: count_parameters(module) for name, module in modules.items()}


class AudioEncoder(nn.Module):
    """Thin wrapper around a Hugging Face audio encoder."""

    def __init__(
        self,
        model_name: str,
        freeze: bool = True,
        local_files_only: bool = False,
    ) -> None:
        _require_runtime_dependencies()
        super().__init__()
        self.model_name = model_name
        self.freeze = freeze
        self.encoder = AutoModel.from_pretrained(
            model_name,
            local_files_only=local_files_only,
        )
        if freeze:
            freeze_module(self.encoder)
            self.encoder.eval()
        elif hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )

    def train(self, mode: bool = True):
        """Keep frozen encoder internals in eval mode even when parent model trains."""

        super().train(mode)
        if self.freeze:
            self.encoder.eval()
        return self

    @property
    def hidden_size(self) -> int:
        return int(self.encoder.config.hidden_size)

    def _compute_frame_attention_mask(
        self,
        attention_mask: torch.Tensor,
        frame_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Derive frame-level mask from waveform-level mask via encoder conv layers."""

        input_lengths = attention_mask.sum(dim=1)
        output_lengths = self.encoder._get_feat_extract_output_lengths(input_lengths).to(torch.long)
        max_frames = frame_embeddings.shape[1]
        indices = torch.arange(max_frames, device=frame_embeddings.device).unsqueeze(0)
        return (indices < output_lengths.unsqueeze(1)).long()

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> AudioEncoderOutput:
        context = torch.no_grad() if self.freeze else nullcontext()
        with context:
            outputs = self.encoder(
                input_values=input_values,
                attention_mask=attention_mask,
                return_dict=True,
            )
            frame_embeddings = outputs.last_hidden_state
            frame_mask = None
            if attention_mask is not None:
                frame_mask = self._compute_frame_attention_mask(attention_mask, frame_embeddings)
            pooled_embedding = masked_mean_pool_tokens(frame_embeddings, frame_mask)
        return AudioEncoderOutput(
            frame_embeddings=frame_embeddings,
            pooled_embedding=pooled_embedding,
            frame_attention_mask=frame_mask,
        )


class TextEncoder(nn.Module):
    """Thin wrapper around a Hugging Face text encoder."""

    def __init__(
        self,
        model_name: str,
        freeze: bool = True,
        local_files_only: bool = False,
    ) -> None:
        _require_runtime_dependencies()
        super().__init__()
        self.model_name = model_name
        self.freeze = freeze
        self.encoder = AutoModel.from_pretrained(
            model_name,
            local_files_only=local_files_only,
        )
        if freeze:
            freeze_module(self.encoder)
            self.encoder.eval()
        elif hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )

    def train(self, mode: bool = True):
        """Keep frozen encoder internals in eval mode even when parent model trains."""

        super().train(mode)
        if self.freeze:
            self.encoder.eval()
        return self

    @property
    def hidden_size(self) -> int:
        return int(self.encoder.config.hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> TextEncoderOutput:
        context = torch.no_grad() if self.freeze else nullcontext()
        with context:
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
            token_embeddings = outputs.last_hidden_state
            pooled_embedding = masked_mean_pool_tokens(
                token_embeddings=token_embeddings,
                attention_mask=attention_mask,
            )
        return TextEncoderOutput(
            token_embeddings=token_embeddings,
            pooled_embedding=pooled_embedding,
        )


def build_encoder_wrappers(config: Mapping[str, Any]) -> dict[str, nn.Module]:
    """Construct the base-MVP audio and text encoders from config."""

    model_cfg = config.get("model", {})
    local_files_only = bool(model_cfg.get("local_files_only", False))
    audio_encoder = AudioEncoder(
        model_name=str(model_cfg["audio_encoder_name"]),
        freeze=bool(model_cfg.get("freeze_audio_encoder", True)),
        local_files_only=local_files_only,
    )
    text_encoder = TextEncoder(
        model_name=str(model_cfg["text_encoder_name"]),
        freeze=bool(model_cfg.get("freeze_text_encoder", True)),
        local_files_only=local_files_only,
    )
    return {
        "audio_encoder": audio_encoder,
        "text_encoder": text_encoder,
    }


# Backward-compatible aliases
FrozenAudioEncoder = AudioEncoder
FrozenTextEncoder = TextEncoder
