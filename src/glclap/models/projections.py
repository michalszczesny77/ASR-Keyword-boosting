"""Projection heads for mapping encoder outputs into a shared space."""

from __future__ import annotations

from collections.abc import Mapping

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
        raise ImportError("torch is required to use projection heads.")


def normalize_embeddings(embeddings: torch.Tensor) -> torch.Tensor:
    """L2-normalize embeddings before cosine-similarity style matching."""

    _require_runtime_dependencies()
    return F.normalize(embeddings, dim=-1)


class ProjectionHead(nn.Module):
    """Single linear projection into the shared embedding space."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        _require_runtime_dependencies()
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, embeddings: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        projected = self.linear(embeddings)
        if normalize:
            return normalize_embeddings(projected)
        return projected


class ModalityProjectionHeads(nn.Module):
    """Audio/text projection heads sharing the same target embedding size."""

    def __init__(
        self,
        audio_input_dim: int,
        text_input_dim: int,
        projection_dim: int,
    ) -> None:
        _require_runtime_dependencies()
        super().__init__()
        self.audio_projection = ProjectionHead(
            input_dim=audio_input_dim,
            output_dim=projection_dim,
        )
        self.text_projection = ProjectionHead(
            input_dim=text_input_dim,
            output_dim=projection_dim,
        )
        self.projection_dim = projection_dim

    def project_audio(
        self,
        embeddings: torch.Tensor,
        normalize: bool = True,
    ) -> torch.Tensor:
        return self.audio_projection(embeddings, normalize=normalize)

    def project_text(
        self,
        embeddings: torch.Tensor,
        normalize: bool = True,
    ) -> torch.Tensor:
        return self.text_projection(embeddings, normalize=normalize)


def build_projection_heads(
    config: Mapping[str, object],
    *,
    audio_input_dim: int,
    text_input_dim: int,
) -> ModalityProjectionHeads:
    """Construct audio/text projection heads from config and encoder sizes."""

    model_cfg = config.get("model", {})
    if not isinstance(model_cfg, Mapping):
        raise TypeError("config['model'] must be a mapping.")

    projection_dim = int(model_cfg.get("projection_dim", 512))
    return ModalityProjectionHeads(
        audio_input_dim=audio_input_dim,
        text_input_dim=text_input_dim,
        projection_dim=projection_dim,
    )
