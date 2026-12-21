"""Keyword retrieval utilities for the base GLCLAP-like MVP."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

try:
    import torch
except ImportError:  # pragma: no cover - handled explicitly at runtime
    torch = None  # type: ignore[assignment]

from src.glclap.models.glclap import GLCLAPModel


def _require_runtime_dependencies() -> None:
    if torch is None:
        raise ImportError("torch is required to use retrieval utilities.")


@dataclass(frozen=True)
class KeywordScore:
    """Scored keyword candidate for one audio sample."""

    keyword: str
    score: float
    hit: bool
    best_frame_index: int | None = None
    per_frame_similarity: list[float] | None = None


@dataclass(frozen=True)
class RetrievalOutput:
    """Ranked retrieval output for one audio sample and one keyword list."""

    ranked_keywords: list[KeywordScore]
    threshold: float
    latency_seconds: float | None = None


def compute_keyword_frame_similarity(
    *,
    audio_frame_embeddings: torch.Tensor,
    keyword_embeddings: torch.Tensor,
    audio_frame_attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute keyword-vs-frame similarity for a single audio sample."""

    _require_runtime_dependencies()
    if audio_frame_embeddings.ndim != 2:
        raise ValueError("audio_frame_embeddings must have shape [T, D].")
    if keyword_embeddings.ndim != 2:
        raise ValueError("keyword_embeddings must have shape [K, D].")
    if audio_frame_embeddings.shape[1] != keyword_embeddings.shape[1]:
        raise ValueError(
            f"Embedding dimensions must match: "
            f"audio={audio_frame_embeddings.shape[1]}, keywords={keyword_embeddings.shape[1]}"
        )
    similarity = keyword_embeddings @ audio_frame_embeddings.transpose(0, 1)
    if audio_frame_attention_mask is not None:
        pad_mask = (audio_frame_attention_mask == 0).unsqueeze(0)
        similarity = similarity.masked_fill(pad_mask, float("-inf"))
    return similarity


def rank_keywords_from_similarity(
    *,
    similarity_matrix: torch.Tensor,
    keywords: Sequence[str],
    threshold: float,
    return_best_frame_index: bool = True,
    return_per_frame_similarity: bool = True,
) -> RetrievalOutput:
    """Convert keyword-frame similarities into ranked retrieval results."""

    _require_runtime_dependencies()
    if similarity_matrix.ndim != 2:
        raise ValueError("similarity_matrix must have shape [K, T].")
    if similarity_matrix.shape[0] != len(keywords):
        raise ValueError("Number of keywords must match similarity_matrix rows.")

    if similarity_matrix.shape[0] == 0:
        return RetrievalOutput(ranked_keywords=[], threshold=float(threshold))

    max_scores, best_frame_indices = similarity_matrix.max(dim=1)
    ranked_indices = torch.argsort(max_scores, descending=True)

    ranked_keywords: list[KeywordScore] = []
    for keyword_index in ranked_indices.tolist():
        score = float(max_scores[keyword_index].item())
        ranked_keywords.append(
            KeywordScore(
                keyword=str(keywords[keyword_index]),
                score=score,
                hit=score >= threshold,
                best_frame_index=(
                    int(best_frame_indices[keyword_index].item())
                    if return_best_frame_index
                    else None
                ),
                per_frame_similarity=(
                    similarity_matrix[keyword_index].detach().cpu().tolist()
                    if return_per_frame_similarity
                    else None
                ),
            )
        )

    return RetrievalOutput(
        ranked_keywords=ranked_keywords,
        threshold=float(threshold),
        latency_seconds=None,
    )


def retrieve_keywords(
    *,
    model: GLCLAPModel,
    audio_input_values: torch.Tensor,
    keyword_input_ids: torch.Tensor,
    keywords: Sequence[str],
    audio_attention_mask: torch.Tensor | None = None,
    keyword_attention_mask: torch.Tensor | None = None,
    threshold: float = 0.5,
    return_best_frame_index: bool = True,
    return_per_frame_similarity: bool = True,
    return_latency: bool = True,
) -> RetrievalOutput:
    """Run single-audio keyword retrieval using the shared GLCLAP text tower."""

    _require_runtime_dependencies()
    model.eval()

    start_time = time.perf_counter()
    with torch.no_grad():
        audio_frame_embeddings, _, audio_frame_mask = model.encode_audio(
            audio_input_values=audio_input_values,
            audio_attention_mask=audio_attention_mask,
        )
        keyword_embeddings = model.encode_text(
            input_ids=keyword_input_ids,
            attention_mask=keyword_attention_mask,
        )

        if audio_frame_embeddings.ndim != 3 or audio_frame_embeddings.shape[0] != 1:
            raise ValueError(
                "retrieve_keywords currently expects a single audio sample with shape [1, T, D]."
            )

        frame_mask_single = audio_frame_mask[0] if audio_frame_mask is not None else None
        similarity_matrix = compute_keyword_frame_similarity(
            audio_frame_embeddings=audio_frame_embeddings[0],
            keyword_embeddings=keyword_embeddings,
            audio_frame_attention_mask=frame_mask_single,
        )
        output = rank_keywords_from_similarity(
            similarity_matrix=similarity_matrix,
            keywords=keywords,
            threshold=threshold,
            return_best_frame_index=return_best_frame_index,
            return_per_frame_similarity=return_per_frame_similarity,
        )

    latency = time.perf_counter() - start_time if return_latency else None
    return RetrievalOutput(
        ranked_keywords=output.ranked_keywords,
        threshold=output.threshold,
        latency_seconds=latency,
    )
