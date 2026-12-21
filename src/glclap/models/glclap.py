"""Core GLCLAP-like model assembly for the base English MVP."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - handled explicitly at runtime
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from src.glclap.models.encoders import (
    AudioEncoder,
    TextEncoder,
    build_encoder_wrappers,
    format_parameter_report,
)
from src.glclap.models.projections import ModalityProjectionHeads, build_projection_heads


def _require_runtime_dependencies() -> None:
    if torch is None or nn is None:
        raise ImportError("torch is required to use the GLCLAP model.")


@dataclass(frozen=True)
class GLCLAPBatch:
    """Minimal batch structure expected by the base-MVP train step."""

    audio_input_values: torch.Tensor
    full_text_input_ids: torch.Tensor
    subtext_input_ids: torch.Tensor
    audio_attention_mask: torch.Tensor | None = None
    full_text_attention_mask: torch.Tensor | None = None
    subtext_attention_mask: torch.Tensor | None = None

    def pin_memory(self) -> GLCLAPBatch:
        return GLCLAPBatch(
            audio_input_values=self.audio_input_values.pin_memory(),
            full_text_input_ids=self.full_text_input_ids.pin_memory(),
            subtext_input_ids=self.subtext_input_ids.pin_memory(),
            audio_attention_mask=self.audio_attention_mask.pin_memory()
            if self.audio_attention_mask is not None
            else None,
            full_text_attention_mask=self.full_text_attention_mask.pin_memory()
            if self.full_text_attention_mask is not None
            else None,
            subtext_attention_mask=self.subtext_attention_mask.pin_memory()
            if self.subtext_attention_mask is not None
            else None,
        )


@dataclass(frozen=True)
class GLCLAPForwardOutput:
    """Normalized embeddings emitted by the base GLCLAP-like forward pass."""

    audio_frame_embeddings: torch.Tensor
    audio_pooled_embeddings: torch.Tensor
    global_text_embeddings: torch.Tensor
    local_text_embeddings: torch.Tensor
    audio_frame_attention_mask: torch.Tensor | None = None


class GLCLAPModel(nn.Module):
    """Base English MVP GLCLAP-like model without losses."""

    def __init__(
        self,
        audio_encoder: AudioEncoder,
        text_encoder: TextEncoder,
        projection_heads: ModalityProjectionHeads,
    ) -> None:
        _require_runtime_dependencies()
        super().__init__()
        self.audio_encoder = audio_encoder
        self.text_encoder = text_encoder
        self.projection_heads = projection_heads

    def encode_audio(
        self,
        *,
        audio_input_values: torch.Tensor,
        audio_attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Encode audio into normalized frame-level and pooled embeddings."""

        raw_audio_outputs = self.audio_encoder(
            input_values=audio_input_values,
            attention_mask=audio_attention_mask,
        )
        audio_frame_embeddings = self.projection_heads.project_audio(
            raw_audio_outputs.frame_embeddings,
            normalize=True,
        )
        audio_pooled_embeddings = self.projection_heads.project_audio(
            raw_audio_outputs.pooled_embedding,
            normalize=True,
        )
        return (
            audio_frame_embeddings,
            audio_pooled_embeddings,
            raw_audio_outputs.frame_attention_mask,
        )

    def encode_text(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode text into normalized pooled embeddings."""

        raw_text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        text_embeddings = self.projection_heads.project_text(
            raw_text_outputs.pooled_embedding,
            normalize=True,
        )
        return text_embeddings

    def forward(
        self,
        *,
        audio_input_values: torch.Tensor,
        full_text_input_ids: torch.Tensor,
        subtext_input_ids: torch.Tensor,
        audio_attention_mask: torch.Tensor | None = None,
        full_text_attention_mask: torch.Tensor | None = None,
        subtext_attention_mask: torch.Tensor | None = None,
    ) -> GLCLAPForwardOutput:
        audio_frame_embeddings, audio_pooled_embeddings, audio_frame_attention_mask = (
            self.encode_audio(
                audio_input_values=audio_input_values,
                audio_attention_mask=audio_attention_mask,
            )
        )
        global_text_embeddings = self.encode_text(
            input_ids=full_text_input_ids,
            attention_mask=full_text_attention_mask,
        )
        local_text_embeddings = self.encode_text(
            input_ids=subtext_input_ids,
            attention_mask=subtext_attention_mask,
        )

        return GLCLAPForwardOutput(
            audio_frame_embeddings=audio_frame_embeddings,
            audio_pooled_embeddings=audio_pooled_embeddings,
            global_text_embeddings=global_text_embeddings,
            local_text_embeddings=local_text_embeddings,
            audio_frame_attention_mask=audio_frame_attention_mask,
        )


def build_glclap_model(config: Mapping[str, Any]) -> GLCLAPModel:
    """Construct the base GLCLAP-like model from config."""

    modules = build_encoder_wrappers(config)
    audio_encoder = modules["audio_encoder"]
    text_encoder = modules["text_encoder"]

    if not isinstance(audio_encoder, AudioEncoder):
        raise TypeError("audio_encoder must be an AudioEncoder instance.")
    if not isinstance(text_encoder, TextEncoder):
        raise TypeError("text_encoder must be a TextEncoder instance.")

    projection_heads = build_projection_heads(
        config,
        audio_input_dim=audio_encoder.hidden_size,
        text_input_dim=text_encoder.hidden_size,
    )

    return GLCLAPModel(
        audio_encoder=audio_encoder,
        text_encoder=text_encoder,
        projection_heads=projection_heads,
    )


def build_model_report(model: GLCLAPModel) -> dict[str, dict[str, int]]:
    """Summarize parameter counts for the assembled model parts."""

    return format_parameter_report(
        {
            "audio_encoder": model.audio_encoder,
            "text_encoder": model.text_encoder,
            "projection_heads": model.projection_heads,
        }
    )
