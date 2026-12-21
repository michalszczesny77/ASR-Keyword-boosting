"""GLCLAP-based per-sample keyword retrieval.

Two entry points:
- `compute_keyword_embeddings`: cache text-tower embeddings for the keyword list.
- `retrieve_per_sample`: forward one audio sample through the audio tower,
  cosine-score against the cached keyword bank, and return the selected subset
  via `mode="top_k"` or `mode="threshold"`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

    from src.glclap.models.glclap import GLCLAPModel


# Clips shorter than this collapse to 0 frames in the data2vec conv stack
# (RuntimeError: "padded input size per channel: (0)") and carry no retrievable
# keywords -> skip retrieval (return []) so the segment falls back to no-prompt.
_MIN_AUDIO_SAMPLES = 1600  # 0.1s @ 16kHz


def compute_keyword_embeddings(
    keyword_list: Sequence[str],
    glclap_model: GLCLAPModel,
    tokenizer: Any,
    *,
    device: str = "cpu",
    batch_size: int = 256,
    max_length: int = 32,
) -> torch.Tensor:
    import torch

    if len(keyword_list) == 0:
        return torch.empty(0, glclap_model.projection_heads.projection_dim)

    glclap_model.eval()
    embeddings: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(keyword_list), batch_size):
            chunk = list(keyword_list[start : start + batch_size])
            tokenized = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = tokenized["input_ids"].to(device)
            attention_mask = tokenized["attention_mask"].to(device)
            chunk_emb = glclap_model.encode_text(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            embeddings.append(chunk_emb.detach().cpu())
    return torch.cat(embeddings, dim=0)


def _load_audio_array(
    audio_path: str | np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    if isinstance(audio_path, np.ndarray):
        return audio_path.astype(np.float32, copy=False)

    import soundfile as sf

    array, sr = sf.read(str(audio_path), always_2d=False, dtype="float32")
    if sr != sample_rate:
        raise ValueError(
            f"Audio file sample rate {sr} does not match expected {sample_rate}. "
            "Resample upstream before calling retrieve_per_sample."
        )
    return array


def retrieve_per_sample(
    audio_path: str | np.ndarray,
    keyword_list: Sequence[str],
    keyword_embeddings: torch.Tensor,
    glclap_model: GLCLAPModel,
    *,
    mode: str,
    top_k: int | None = None,
    threshold: float | None = None,
    sample_rate: int = 16000,
    device: str = "cuda",
) -> list[str]:
    """Return subset of keyword_list selected by GLCLAP retrieval for one audio sample.

    Result is sorted by similarity descending. Each keyword is scored by its MAX cosine
    over audio frames (the local/frame-level head, trained on 1-5 word subtext spans ~=
    keywords), mirroring losses.compute_local_logits. The global pooled head was trained
    on full transcripts and is too coarse to discriminate single keywords. Frame
    embeddings and the keyword bank are L2-normalized by GLCLAP's projection heads, so
    the inner product is cosine similarity.
    """
    import torch

    if mode == "top_k":
        if top_k is None:
            raise ValueError("mode='top_k' requires top_k argument.")
        if threshold is not None:
            raise ValueError("mode='top_k' must not pass threshold.")
    elif mode == "threshold":
        if threshold is None:
            raise ValueError("mode='threshold' requires threshold argument.")
        if top_k is not None:
            raise ValueError("mode='threshold' must not pass top_k.")
    else:
        raise ValueError(f"Unknown mode: {mode!r}. Expected 'top_k' or 'threshold'.")

    if len(keyword_list) == 0:
        return []

    if keyword_embeddings.shape[0] != len(keyword_list):
        raise ValueError(
            f"keyword_embeddings has {keyword_embeddings.shape[0]} rows "
            f"but keyword_list has {len(keyword_list)} entries."
        )

    array = _load_audio_array(audio_path, sample_rate)
    if array.shape[-1] < _MIN_AUDIO_SAMPLES:
        return []

    glclap_model.eval()
    audio = torch.as_tensor(array, dtype=torch.float32).unsqueeze(0).to(device)
    audio_mask = torch.ones(1, audio.shape[-1], dtype=torch.long, device=device)
    keyword_bank = keyword_embeddings.to(device)

    with torch.no_grad():
        audio_frames, _, frame_mask = glclap_model.encode_audio(
            audio_input_values=audio,
            audio_attention_mask=audio_mask,
        )
        # Local frame-level keyword spotting: each keyword's score is its max cosine over
        # audio frames, mirroring losses.compute_local_logits (the head trained on short
        # subtext spans). audio_frames: [1, T, D]; keyword_bank: [Q, D] -> sims [1, Q, T].
        frame_sims = torch.einsum("btd,qd->bqt", audio_frames, keyword_bank)
        if frame_mask is not None:
            frame_sims = frame_sims.masked_fill((frame_mask == 0).unsqueeze(1), float("-inf"))
        scores = frame_sims.max(dim=-1).values.squeeze(0).detach().cpu()

    if mode == "top_k":
        k = min(int(top_k), scores.numel())
        if k <= 0:
            return []
        top = torch.topk(scores, k=k)
        indices = top.indices.tolist()
    else:
        mask = scores >= float(threshold)
        selected_indices = mask.nonzero(as_tuple=False).flatten()
        if selected_indices.numel() == 0:
            return []
        sorted_indices = selected_indices[torch.argsort(scores[selected_indices], descending=True)]
        indices = sorted_indices.tolist()

    return [keyword_list[i] for i in indices]
