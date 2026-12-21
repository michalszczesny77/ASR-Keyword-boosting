"""Minimal end-to-end smoke runner for the base GLCLAP-like MVP."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import BertTokenizer

from src.common.config import load_config
from src.glclap.data import build_librispeech_datasets, sample_random_subtext
from src.glclap.models import GLCLAPBatch, GLCLAPModel, build_glclap_loss, build_glclap_model
from src.glclap.training.frozen import build_optimizer, run_single_train_step


@dataclass(frozen=True)
class SmokeRunOutput:
    """Lightweight summary from a single synthetic smoke step."""

    total_loss: float
    global_loss: float
    local_loss: float
    audio_frame_shape: tuple[int, ...]
    audio_pooled_shape: tuple[int, ...]
    global_text_shape: tuple[int, ...]
    local_text_shape: tuple[int, ...]


def _pad_audio_waveforms(waveforms: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad mono audio waveforms to a common length and build an attention mask."""

    squeezed = [waveform.squeeze(0) for waveform in waveforms]
    lengths = [waveform.shape[0] for waveform in squeezed]
    padded = pad_sequence(squeezed, batch_first=True)
    attention_mask = torch.zeros_like(padded, dtype=torch.long)
    for index, length in enumerate(lengths):
        attention_mask[index, :length] = 1
    return padded, attention_mask


def _truncate_waveform(waveform: torch.Tensor, max_num_samples: int) -> torch.Tensor:
    """Truncate a waveform to a fixed maximum length for fast smoke runs."""

    if waveform.shape[-1] <= max_num_samples:
        return waveform
    return waveform[..., :max_num_samples]


def _resolve_token_id(raw_value: Any, fallback: int) -> int:
    """Return a tokenizer/config token id with a safe integer fallback."""

    if raw_value is None:
        return fallback
    return int(raw_value)


def build_synthetic_smoke_batch(config: dict[str, Any], model: GLCLAPModel) -> GLCLAPBatch:
    """Construct a tiny synthetic batch that exercises the full stack."""

    data_cfg = config.get("data", {})
    batch_size = 5
    vocab_size = int(model.text_encoder.encoder.config.vocab_size)
    cls_token_id = _resolve_token_id(
        getattr(model.text_encoder.encoder.config, "cls_token_id", None),
        101,
    )
    sep_token_id = _resolve_token_id(
        getattr(model.text_encoder.encoder.config, "sep_token_id", None),
        102,
    )
    pad_token_id = _resolve_token_id(
        getattr(model.text_encoder.encoder.config, "pad_token_id", None),
        0,
    )

    full_seq_len = 12
    subtext_seq_len = 6

    full_text = torch.randint(999, vocab_size, (batch_size, full_seq_len), dtype=torch.long)
    subtext = torch.randint(999, vocab_size, (batch_size, subtext_seq_len), dtype=torch.long)
    full_text[:, 0] = cls_token_id
    subtext[:, 0] = cls_token_id
    full_text[:, -1] = sep_token_id
    subtext[:, -1] = sep_token_id
    full_text_attention_mask = torch.ones_like(full_text, dtype=torch.long)
    subtext_attention_mask = torch.ones_like(subtext, dtype=torch.long)

    # Make the last example slightly shorter so the smoke batch touches padding too.
    full_text[-1, -3:] = pad_token_id
    subtext[-1, -2:] = pad_token_id
    full_text_attention_mask[-1, -3:] = 0
    subtext_attention_mask[-1, -2:] = 0

    sample_rate = int(data_cfg.get("sample_rate", 16000))
    audio = torch.randn(batch_size, sample_rate)
    audio_attention_mask = torch.ones_like(audio, dtype=torch.long)

    return GLCLAPBatch(
        audio_input_values=audio,
        full_text_input_ids=full_text,
        subtext_input_ids=subtext,
        audio_attention_mask=audio_attention_mask,
        full_text_attention_mask=full_text_attention_mask,
        subtext_attention_mask=subtext_attention_mask,
    )


def build_real_smoke_batch(config: dict[str, Any], model: GLCLAPModel) -> GLCLAPBatch:
    """Build one real mini-batch from local LibriSpeech data."""

    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    subtext_cfg = config.get("subtext", {})
    data_root = Path(str(paths_cfg.get("data_root", "data/librispeech")))
    if not data_root.exists():
        raise FileNotFoundError(
            f"LibriSpeech data root not found at {data_root}. "
            "Download or place the dataset locally before running --mode real."
        )

    datasets = build_librispeech_datasets(config)
    train_dataset = datasets["train"]
    batch_size = 5
    max_smoke_duration_seconds = 5
    sample_rate = int(data_cfg.get("sample_rate", 16000))
    max_num_samples = sample_rate * max_smoke_duration_seconds
    samples = [train_dataset[index] for index in range(min(batch_size, len(train_dataset)))]
    if len(samples) < batch_size:
        raise ValueError(
            f"Need at least {batch_size} training samples for real-data smoke, found {len(samples)}."
        )

    tokenizer = BertTokenizer.from_pretrained(
        model.text_encoder.model_name,
        local_files_only=True,
    )
    transcripts = [sample.transcript for sample in samples]
    subtexts = [
        sample_random_subtext(
            sample.transcript,
            min_words=int(subtext_cfg.get("min_words", 1)),
            max_words=int(subtext_cfg.get("max_words", 5)),
        ).text
        for sample in samples
    ]

    full_text = tokenizer(transcripts, padding=True, return_tensors="pt")
    subtext = tokenizer(subtexts, padding=True, return_tensors="pt")
    audio_input_values, audio_attention_mask = _pad_audio_waveforms(
        [_truncate_waveform(sample.waveform, max_num_samples) for sample in samples]
    )

    return GLCLAPBatch(
        audio_input_values=audio_input_values,
        full_text_input_ids=full_text["input_ids"],
        subtext_input_ids=subtext["input_ids"],
        audio_attention_mask=audio_attention_mask,
        full_text_attention_mask=full_text.get("attention_mask"),
        subtext_attention_mask=subtext.get("attention_mask"),
    )


def run_smoke_test(config_path: str, mode: str = "synthetic") -> SmokeRunOutput:
    """Build model/loss/optimizer and execute one smoke train step."""

    config = load_config(config_path)
    model_cfg = config.setdefault("model", {})
    model_cfg["local_files_only"] = True
    model = build_glclap_model(config)
    loss_module = build_glclap_loss(config)
    optimizer = build_optimizer(config, model=model, loss_module=loss_module)
    if mode == "synthetic":
        batch = build_synthetic_smoke_batch(config, model)
    elif mode == "real":
        batch = build_real_smoke_batch(config, model)
    else:
        raise ValueError(f"Unsupported smoke mode: {mode}")
    step_output = run_single_train_step(
        config=config,
        model=model,
        loss_module=loss_module,
        optimizer=optimizer,
        batch=batch,
        gradient_clip_norm=float(config.get("training", {}).get("gradient_clip_norm", 1.0)),
    )

    forward_output = step_output.forward_output
    loss_output = step_output.loss_output
    return SmokeRunOutput(
        total_loss=float(loss_output.total_loss.item()),
        global_loss=float(loss_output.global_loss.item()),
        local_loss=float(loss_output.local_loss.item()),
        audio_frame_shape=tuple(forward_output.audio_frame_embeddings.shape),
        audio_pooled_shape=tuple(forward_output.audio_pooled_embeddings.shape),
        global_text_shape=tuple(forward_output.global_text_embeddings.shape),
        local_text_shape=tuple(forward_output.local_text_embeddings.shape),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one GLCLAP smoke step.")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--mode",
        choices=("synthetic", "real"),
        default="synthetic",
        help="Whether to use a synthetic batch or one real mini-batch from LibriSpeech.",
    )
    args = parser.parse_args()

    output = run_smoke_test(args.config, mode=args.mode)
    print(f"Smoke test completed (mode={args.mode}).")
    print(f"total_loss={output.total_loss:.6f}")
    print(f"global_loss={output.global_loss:.6f}")
    print(f"local_loss={output.local_loss:.6f}")
    print(f"audio_frame_shape={output.audio_frame_shape}")
    print(f"audio_pooled_shape={output.audio_pooled_shape}")
    print(f"global_text_shape={output.global_text_shape}")
    print(f"local_text_shape={output.local_text_shape}")


if __name__ == "__main__":
    main()
