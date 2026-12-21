"""CTC forced alignment for per-word timestamps using torchaudio."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torchaudio


@dataclass(frozen=True)
class WordTimestamp:
    word: str
    start_sec: float
    end_sec: float
    score: float


_ctc_model = None
_ctc_labels = None


def _load_ctc_model(device: str = "cpu"):
    global _ctc_model, _ctc_labels
    if _ctc_model is None:
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        _ctc_model = bundle.get_model().to(device)
        _ctc_model.eval()
        _ctc_labels = bundle.get_labels()
    elif next(_ctc_model.parameters()).device != torch.device(device):
        _ctc_model = _ctc_model.to(device)
    return _ctc_model, _ctc_labels


def get_word_timestamps(
    waveform: torch.Tensor,
    transcript: str,
    device: str = "cpu",
) -> list[WordTimestamp]:
    """Run CTC forced alignment to get per-word timestamps.

    Args:
        waveform: Audio tensor [1, num_samples] at 16kHz.
        transcript: Space-separated words (uppercase or lowercase).
        device: Device for CTC model inference.

    Returns:
        List of WordTimestamp, one per word in transcript order.
    """
    model, labels = _load_ctc_model(device)
    label_to_idx = {l: i for i, l in enumerate(labels)}
    blank_idx = label_to_idx["-"]
    word_sep_idx = label_to_idx["|"]

    waveform = waveform.to(device)
    with torch.no_grad():
        emissions, _ = model(waveform)
    emissions = torch.log_softmax(emissions, dim=-1)

    transcript_upper = transcript.upper()
    words = transcript_upper.split()
    target_tokens = []
    for i, word in enumerate(words):
        if i > 0:
            target_tokens.append(word_sep_idx)
        for char in word:
            if char in label_to_idx:
                target_tokens.append(label_to_idx[char])

    targets = torch.tensor([target_tokens], dtype=torch.int32, device=device)

    aligned_tokens, aligned_scores = torchaudio.functional.forced_align(
        emissions, targets, blank=blank_idx
    )

    token_spans = torchaudio.functional.merge_tokens(
        aligned_tokens[0], aligned_scores[0], blank=blank_idx
    )

    total_duration = waveform.shape[1] / 16000
    num_ctc_frames = emissions.shape[1]
    sec_per_frame = total_duration / num_ctc_frames

    original_words = transcript.split()
    word_timestamps = []
    word_idx = 0
    current_word_start = None
    current_word_end = None
    current_scores = []

    for span in token_spans:
        token_label = labels[span.token]

        if token_label == "|":
            if current_word_start is not None and word_idx < len(original_words):
                word_timestamps.append(
                    WordTimestamp(
                        word=original_words[word_idx],
                        start_sec=current_word_start * sec_per_frame,
                        end_sec=current_word_end * sec_per_frame,
                        score=sum(current_scores) / max(len(current_scores), 1),
                    )
                )
                word_idx += 1
            current_word_start = None
            current_word_end = None
            current_scores = []
        else:
            if current_word_start is None:
                current_word_start = span.start
            current_word_end = span.end
            current_scores.append(span.score)

    if current_word_start is not None and word_idx < len(original_words):
        word_timestamps.append(
            WordTimestamp(
                word=original_words[word_idx],
                start_sec=current_word_start * sec_per_frame,
                end_sec=current_word_end * sec_per_frame,
                score=sum(current_scores) / max(len(current_scores), 1),
            )
        )

    return word_timestamps
