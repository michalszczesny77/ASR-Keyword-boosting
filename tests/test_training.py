"""Tests for training-loop utilities and soundfile-backed data loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import soundfile as sf
import torch
from torch import nn
from torch.utils.data import Dataset

from src.glclap.data.dataloader import AudioLengthBatchSampler
from src.glclap.data.dataset import CombinedLibriSpeechDataset, LibriSpeechSample
from src.glclap.models.encoders import (
    AudioEncoder,
    AudioEncoderOutput,
    TextEncoder,
    TextEncoderOutput,
    masked_mean_pool_tokens,
)
from src.glclap.models.glclap import GLCLAPBatch, GLCLAPModel
from src.glclap.models.losses import GLCLAPLoss, GLCLAPLossOutput
from src.glclap.models.projections import ModalityProjectionHeads
from src.glclap.training.frozen import (
    TrainingState,
    build_optimizer,
    load_checkpoint,
    run_training_epoch,
    save_checkpoint,
)
from src.glclap.training.unfrozen import (
    build_unfrozen_optimizer,
    load_unfrozen_checkpoint,
    save_unfrozen_checkpoint,
)


@dataclass(frozen=True)
class _TinyForwardOutput:
    audio_frame_embeddings: torch.Tensor
    audio_pooled_embeddings: torch.Tensor
    global_text_embeddings: torch.Tensor
    local_text_embeddings: torch.Tensor
    audio_frame_attention_mask: torch.Tensor | None = None


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.audio_scale = nn.Parameter(torch.tensor(1.0))
        self.text_scale = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        *,
        audio_input_values: torch.Tensor,
        full_text_input_ids: torch.Tensor,
        subtext_input_ids: torch.Tensor,
        audio_attention_mask: torch.Tensor | None = None,
        full_text_attention_mask: torch.Tensor | None = None,
        subtext_attention_mask: torch.Tensor | None = None,
    ) -> _TinyForwardOutput:
        audio_mean = audio_input_values.mean(dim=1, keepdim=True) * self.audio_scale
        full_text_mean = full_text_input_ids.float().mean(dim=1, keepdim=True) * self.text_scale
        subtext_mean = subtext_input_ids.float().mean(dim=1, keepdim=True) * self.text_scale
        return _TinyForwardOutput(
            audio_frame_embeddings=audio_mean.unsqueeze(-1),
            audio_pooled_embeddings=audio_mean,
            global_text_embeddings=full_text_mean,
            local_text_embeddings=subtext_mean,
        )


class _TinyLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.loss_scale = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        *,
        audio_pooled_embeddings: torch.Tensor,
        global_text_embeddings: torch.Tensor,
        audio_frame_embeddings: torch.Tensor,
        local_text_embeddings: torch.Tensor,
        audio_frame_attention_mask: torch.Tensor | None = None,
    ) -> GLCLAPLossOutput:
        global_loss = ((audio_pooled_embeddings - global_text_embeddings) ** 2).mean()
        local_loss = ((audio_frame_embeddings.squeeze(-1) - local_text_embeddings) ** 2).mean()
        global_loss = global_loss * self.loss_scale
        local_loss = local_loss * self.loss_scale
        total_loss = global_loss + local_loss
        batch_size = audio_pooled_embeddings.shape[0]
        logits = torch.eye(batch_size, dtype=audio_pooled_embeddings.dtype)
        return GLCLAPLossOutput(
            global_loss=global_loss,
            local_loss=local_loss,
            total_loss=total_loss,
            temperature=torch.tensor(1.0),
            global_logits=logits,
            local_logits=logits,
        )


class _FakeHFEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleConfig()
        self.dropout = nn.Dropout(p=0.5)
        self.linear = nn.Linear(4, 4)

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class SimpleConfig:
    def __init__(self, hidden_size: int = 4) -> None:
        self.hidden_size = hidden_size
        self.vocab_size = 32


class _FakeAudioEncoder(nn.Module):
    def __init__(self, hidden_size: int = 4) -> None:
        super().__init__()
        self.config = SimpleConfig()
        self.config.hidden_size = hidden_size

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> AudioEncoderOutput:
        batch_size = input_values.shape[0]
        frame_embeddings = torch.ones(batch_size, 3, self.config.hidden_size)
        pooled_embedding = frame_embeddings.mean(dim=1)
        return AudioEncoderOutput(
            frame_embeddings=frame_embeddings,
            pooled_embedding=pooled_embedding,
        )


class _FakeTextEncoder(nn.Module):
    def __init__(self, value: float = 1.0, hidden_size: int = 4) -> None:
        super().__init__()
        self.config = SimpleConfig()
        self.config.hidden_size = hidden_size
        self.value = value

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> TextEncoderOutput:
        batch_size = input_ids.shape[0]
        sequence_length = input_ids.shape[1]
        token_embeddings = torch.full(
            (batch_size, sequence_length, self.config.hidden_size),
            fill_value=self.value,
        )
        pooled_embedding = masked_mean_pool_tokens(
            token_embeddings=token_embeddings,
            attention_mask=attention_mask,
        )
        return TextEncoderOutput(
            token_embeddings=token_embeddings,
            pooled_embedding=pooled_embedding,
        )


class _LengthOnlyDataset(Dataset[LibriSpeechSample]):
    def __init__(self, lengths: list[int]) -> None:
        self.lengths = lengths

    def __len__(self) -> int:
        return len(self.lengths)

    def get_audio_num_frames(self, index: int) -> int:
        return self.lengths[index]

    def __getitem__(self, index: int) -> LibriSpeechSample:
        raise AssertionError("Bucketing should not load waveform samples.")


def _make_batch(offset: float) -> GLCLAPBatch:
    audio = torch.tensor(
        [
            [offset + 0.0, offset + 1.0, offset + 2.0],
            [offset + 3.0, offset + 4.0, offset + 5.0],
        ],
        dtype=torch.float32,
    )
    full_text = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
    subtext = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
    attention_mask = torch.ones_like(audio, dtype=torch.long)
    return GLCLAPBatch(
        audio_input_values=audio,
        full_text_input_ids=full_text,
        subtext_input_ids=subtext,
        audio_attention_mask=attention_mask,
        full_text_attention_mask=torch.ones_like(full_text, dtype=torch.long),
        subtext_attention_mask=torch.ones_like(subtext, dtype=torch.long),
    )


def test_masked_mean_pool_tokens_ignores_padding_and_differs_from_cls() -> None:
    token_embeddings = torch.tensor(
        [
            [
                [10.0, 10.0],
                [2.0, 4.0],
                [6.0, 8.0],
                [100.0, 100.0],
            ]
        ]
    )
    attention_mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.long)

    pooled = masked_mean_pool_tokens(token_embeddings, attention_mask)
    cls_pooled = token_embeddings[:, 0, :]

    assert torch.allclose(pooled, torch.tensor([[6.0, 22.0 / 3.0]]))
    assert not torch.allclose(pooled, cls_pooled)


def test_frozen_encoders_stay_eval_after_parent_train() -> None:
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        audio_encoder = AudioEncoder("fake-audio", freeze=True)
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        text_encoder = TextEncoder("fake-text", freeze=True)
    projection_heads = ModalityProjectionHeads(
        audio_input_dim=4,
        text_input_dim=4,
        projection_dim=2,
    )
    model = GLCLAPModel(
        audio_encoder=audio_encoder,
        text_encoder=text_encoder,
        projection_heads=projection_heads,
    )

    model.train()

    assert model.audio_encoder.encoder.training is False
    assert model.text_encoder.encoder.training is False
    assert model.projection_heads.training is True
    trainable_names = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    assert trainable_names == {
        "projection_heads.audio_projection.linear.weight",
        "projection_heads.audio_projection.linear.bias",
        "projection_heads.text_projection.linear.weight",
        "projection_heads.text_projection.linear.bias",
    }


def test_optimizer_includes_projection_heads_and_temperature_only() -> None:
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        audio_encoder = AudioEncoder("fake-audio", freeze=True)
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        text_encoder = TextEncoder("fake-text", freeze=True)
    model = GLCLAPModel(
        audio_encoder=audio_encoder,
        text_encoder=text_encoder,
        projection_heads=ModalityProjectionHeads(
            audio_input_dim=4,
            text_input_dim=4,
            projection_dim=2,
        ),
    )
    loss_module = GLCLAPLoss(learnable_temperature=True)

    optimizer = build_optimizer(
        {"training": {"learning_rate": 0.01, "weight_decay": 0.0}},
        model=model,
        loss_module=loss_module,
    )
    optimized_param_ids = {
        id(parameter) for group in optimizer.param_groups for parameter in group["params"]
    }
    expected_param_ids = {
        id(parameter)
        for parameter in list(model.projection_heads.parameters()) + list(loss_module.parameters())
        if parameter.requires_grad
    }
    encoder_param_ids = {
        id(parameter)
        for parameter in list(model.audio_encoder.parameters())
        + list(model.text_encoder.parameters())
    }

    assert optimized_param_ids == expected_param_ids
    assert optimized_param_ids.isdisjoint(encoder_param_ids)


def test_glclap_forward_output_is_lightweight() -> None:
    model = GLCLAPModel(
        audio_encoder=_FakeAudioEncoder(),  # type: ignore[arg-type]
        text_encoder=_FakeTextEncoder(value=2.0),  # type: ignore[arg-type]
        projection_heads=ModalityProjectionHeads(
            audio_input_dim=4,
            text_input_dim=4,
            projection_dim=2,
        ),
    )
    output = model(
        audio_input_values=torch.ones(2, 160),
        full_text_input_ids=torch.ones(2, 4, dtype=torch.long),
        subtext_input_ids=torch.ones(2, 3, dtype=torch.long),
        audio_attention_mask=torch.ones(2, 160, dtype=torch.long),
        full_text_attention_mask=torch.ones(2, 4, dtype=torch.long),
        subtext_attention_mask=torch.ones(2, 3, dtype=torch.long),
    )

    assert set(output.__dataclass_fields__) == {
        "audio_frame_embeddings",
        "audio_pooled_embeddings",
        "global_text_embeddings",
        "local_text_embeddings",
        "audio_frame_attention_mask",
    }
    assert output.audio_frame_embeddings.shape == (2, 3, 2)
    assert output.audio_pooled_embeddings.shape == (2, 2)
    assert output.global_text_embeddings.shape == (2, 2)
    assert output.local_text_embeddings.shape == (2, 2)


def test_run_training_epoch_respects_gradient_accumulation_steps() -> None:
    model = _TinyModel()
    loss_module = _TinyLoss()
    optimizer = torch.optim.SGD(
        list(model.parameters()) + list(loss_module.parameters()),
        lr=0.01,
    )
    batches = [_make_batch(offset) for offset in (0.0, 1.0, 2.0, 3.0, 4.0)]
    config = {
        "data": {"sample_rate": 16000},
        "training": {"gradient_accumulation_steps": 2},
    }

    original_step = optimizer.step
    step_calls: list[int] = []

    def counted_step(*args, **kwargs):
        step_calls.append(1)
        return original_step(*args, **kwargs)

    optimizer.step = counted_step  # type: ignore[method-assign]
    summary = run_training_epoch(
        config=config,
        model=model,  # type: ignore[arg-type]
        loss_module=loss_module,  # type: ignore[arg-type]
        optimizer=optimizer,
        train_batches=batches,
        device="cpu",
    )

    assert len(step_calls) == 3
    assert summary.optimizer_steps == 3
    assert summary.total_loss > 0.0
    assert summary.batch_mean_seconds >= 0.0


def test_combined_librispeech_dataset_loads_flac_with_soundfile(tmp_path: Path) -> None:
    root = tmp_path / "librispeech"
    split_dir = root / "LibriSpeech" / "train-clean-100" / "1" / "2"
    split_dir.mkdir(parents=True)

    audio_path = split_dir / "1-2-0000.flac"
    waveform = torch.linspace(-0.25, 0.25, steps=1600, dtype=torch.float32).numpy()
    sf.write(audio_path, waveform, 16000)
    transcript_path = split_dir / "1-2.trans.txt"
    transcript_path.write_text("1-2-0000 HELLO    WORLD\n", encoding="utf-8")

    dataset = CombinedLibriSpeechDataset(root=root, splits=["train-clean-100"], sample_rate=16000)
    sample = dataset[0]

    assert sample.sample_id == "1-2-0000"
    assert sample.transcript == "hello world"
    assert sample.waveform.shape == (1, 1600)
    assert sample.sample_rate == 16000
    assert sample.audio_num_frames == 1600


def test_audio_length_batch_sampler_groups_similar_lengths_without_loading_samples() -> None:
    dataset = _LengthOnlyDataset([100, 10, 20, 90, 30, 80])
    sampler = AudioLengthBatchSampler(
        dataset,
        batch_size=2,
        bucket_size_multiplier=10,
        shuffle=False,
    )

    batches = list(sampler)

    assert batches == [[1, 2], [4, 5], [3, 0]]


def test_gradient_flows_through_projection_heads_only():
    from src.glclap.models.losses import build_glclap_loss
    from src.glclap.models.projections import build_projection_heads

    audio_enc = _FakeAudioEncoder(hidden_size=4)
    text_enc = _FakeTextEncoder(hidden_size=4)
    model = GLCLAPModel(
        audio_enc,
        text_enc,
        build_projection_heads(
            {"model": {"projection_dim": 8}},
            audio_input_dim=4,
            text_input_dim=4,
        ),
    )
    loss_module = build_glclap_loss(
        {"model": {"learnable_temperature": True, "temperature_init": 0.07}}
    )

    proj_snapshot = {n: p.clone() for n, p in model.projection_heads.named_parameters()}

    optimizer = torch.optim.AdamW(
        [p for p in list(model.parameters()) + list(loss_module.parameters()) if p.requires_grad],
        lr=1e-2,
    )

    B = 2
    output = model(
        audio_input_values=torch.randn(B, 16000),
        full_text_input_ids=torch.randint(0, 100, (B, 5)),
        subtext_input_ids=torch.randint(0, 100, (B, 3)),
    )
    loss_out = loss_module(
        audio_pooled_embeddings=output.audio_pooled_embeddings,
        global_text_embeddings=output.global_text_embeddings,
        audio_frame_embeddings=output.audio_frame_embeddings,
        local_text_embeddings=output.local_text_embeddings,
        audio_frame_attention_mask=output.audio_frame_attention_mask,
    )

    optimizer.zero_grad()
    loss_out.total_loss.backward()
    optimizer.step()

    for name, param in model.projection_heads.named_parameters():
        assert not torch.allclose(param, proj_snapshot[name]), f"{name} didn't change"


def test_symmetric_contrastive_loss_identity():
    from src.glclap.models.losses import symmetric_contrastive_loss

    logits = torch.eye(4) * 10.0
    loss = symmetric_contrastive_loss(logits)
    assert loss.item() < 0.1


def test_symmetric_contrastive_loss_random():
    from src.glclap.models.losses import symmetric_contrastive_loss

    torch.manual_seed(42)
    logits = torch.randn(4, 4)
    loss = symmetric_contrastive_loss(logits)
    assert loss.item() > 1.0


def test_local_logits_masks_padded_frames():
    from src.glclap.models.losses import compute_local_logits

    torch.manual_seed(42)
    B, T, D = 2, 5, 8
    audio = torch.randn(B, T, D)
    text = torch.randn(B, D)
    temperature = torch.tensor(1.0)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])

    logits_masked = compute_local_logits(audio, text, temperature, audio_frame_attention_mask=mask)
    logits_manual = compute_local_logits(audio[:1, :3, :], text[:1], temperature)
    assert torch.allclose(logits_masked[0, 0], logits_manual[0, 0], atol=1e-5)


def test_temperature_clamp_gradient_in_log_space():
    from src.glclap.models.losses import LearnableTemperature

    # Below min: output clamped to min
    temp_below = LearnableTemperature(initial_temperature=0.005, min_temperature=0.01)
    t_below = temp_below()
    assert t_below.item() >= 0.01 - 1e-7

    # Within range: gradient must flow
    temp_within = LearnableTemperature(initial_temperature=0.07, min_temperature=0.01)
    t_within = temp_within()
    t_within.backward()
    assert temp_within.log_temperature.grad is not None
    assert temp_within.log_temperature.grad.item() != 0.0


def test_checkpoint_round_trip(tmp_path):
    from src.glclap.models.losses import build_glclap_loss
    from src.glclap.models.projections import build_projection_heads

    proj_cfg = {"model": {"projection_dim": 8}}
    loss_cfg = {"model": {"learnable_temperature": True, "temperature_init": 0.07}}
    config = {**proj_cfg, **loss_cfg, "training": {}}

    model = GLCLAPModel(
        _FakeAudioEncoder(hidden_size=4),
        _FakeTextEncoder(hidden_size=4),
        build_projection_heads(proj_cfg, audio_input_dim=4, text_input_dim=4),
    )
    loss_module = build_glclap_loss(loss_cfg)
    optimizer = torch.optim.AdamW(
        [p for p in list(model.parameters()) + list(loss_module.parameters()) if p.requires_grad],
        lr=1e-2,
    )

    out = model(
        audio_input_values=torch.randn(2, 16000),
        full_text_input_ids=torch.randint(0, 100, (2, 5)),
        subtext_input_ids=torch.randint(0, 100, (2, 3)),
    )
    loss_out = loss_module(
        audio_pooled_embeddings=out.audio_pooled_embeddings,
        global_text_embeddings=out.global_text_embeddings,
        audio_frame_embeddings=out.audio_frame_embeddings,
        local_text_embeddings=out.local_text_embeddings,
    )
    optimizer.zero_grad()
    loss_out.total_loss.backward()
    optimizer.step()

    state = TrainingState(current_epoch=5, best_validation_loss=1.23, epochs_without_improvement=2)
    ckpt_path = tmp_path / "test.pt"
    save_checkpoint(
        checkpoint_path=ckpt_path,
        model=model,
        loss_module=loss_module,
        optimizer=optimizer,
        state=state,
        config=config,
    )

    model2 = GLCLAPModel(
        _FakeAudioEncoder(hidden_size=4),
        _FakeTextEncoder(hidden_size=4),
        build_projection_heads(proj_cfg, audio_input_dim=4, text_input_dim=4),
    )
    loss2 = build_glclap_loss(loss_cfg)
    opt2 = torch.optim.AdamW(
        [p for p in list(model2.parameters()) + list(loss2.parameters()) if p.requires_grad],
        lr=1e-2,
    )
    loaded_state = load_checkpoint(
        checkpoint_path=ckpt_path,
        model=model2,
        loss_module=loss2,
        optimizer=opt2,
    )

    assert loaded_state.current_epoch == 5
    assert loaded_state.best_validation_loss == 1.23
    assert loaded_state.epochs_without_improvement == 2
    for (n1, p1), (_n2, p2) in zip(
        model.projection_heads.named_parameters(),
        model2.projection_heads.named_parameters(),
        strict=False,
    ):
        assert torch.allclose(p1, p2), f"Mismatch in {n1}"


def test_unfrozen_optimizer_includes_encoder_params():
    """Unfrozen optimizer must include encoder parameters with separate LR."""
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        audio_encoder = AudioEncoder("fake-audio", freeze=False)
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        text_encoder = TextEncoder("fake-text", freeze=False)
    model = GLCLAPModel(
        audio_encoder=audio_encoder,
        text_encoder=text_encoder,
        projection_heads=ModalityProjectionHeads(
            audio_input_dim=4,
            text_input_dim=4,
            projection_dim=2,
        ),
    )
    loss_module = GLCLAPLoss(learnable_temperature=True)

    config = {
        "training": {
            "learning_rate": 5e-4,
            "encoder_lr": 1e-5,
            "weight_decay": 0.01,
        }
    }
    optimizer = build_unfrozen_optimizer(config, model=model, loss_module=loss_module)

    optimized_param_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    encoder_param_ids = {
        id(p)
        for p in list(model.audio_encoder.parameters()) + list(model.text_encoder.parameters())
    }
    projection_param_ids = {id(p) for p in model.projection_heads.parameters()}

    # Encoder params ARE in the optimizer (unlike frozen)
    assert not optimized_param_ids.isdisjoint(encoder_param_ids)
    # Projection params also in optimizer
    assert projection_param_ids.issubset(optimized_param_ids)

    # Check separate LR groups
    lr_groups = {group["lr"] for group in optimizer.param_groups}
    assert 1e-5 in lr_groups  # encoder LR
    assert 5e-4 in lr_groups  # projection LR


def test_unfrozen_checkpoint_saves_encoder_weights(tmp_path):
    """Unfrozen checkpoint must include encoder state dicts."""
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        audio_encoder = AudioEncoder("fake-audio", freeze=False)
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        text_encoder = TextEncoder("fake-text", freeze=False)
    model = GLCLAPModel(
        audio_encoder=audio_encoder,
        text_encoder=text_encoder,
        projection_heads=ModalityProjectionHeads(
            audio_input_dim=4,
            text_input_dim=4,
            projection_dim=2,
        ),
    )
    loss_module = GLCLAPLoss(learnable_temperature=True)
    config = {"training": {"learning_rate": 5e-4, "encoder_lr": 1e-5, "weight_decay": 0.01}}
    optimizer = build_unfrozen_optimizer(config, model=model, loss_module=loss_module)

    state = TrainingState(current_epoch=3, best_validation_loss=0.5, epochs_without_improvement=0)
    ckpt_path = tmp_path / "unfrozen_test.pt"

    save_unfrozen_checkpoint(
        checkpoint_path=ckpt_path,
        model=model,
        loss_module=loss_module,
        optimizer=optimizer,
        state=state,
        config=config,
    )

    payload = torch.load(ckpt_path, weights_only=False)
    assert "model_state_dict" in payload  # full model, not just projection_heads
    assert "loss_state_dict" in payload
    # optimizer_state_dict only saved when save_optimizer_state: true in config
    assert "optimizer_state_dict" not in payload


def test_unfrozen_checkpoint_round_trip(tmp_path):
    """Save and load unfrozen checkpoint, verify encoder weights restored."""
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        audio_enc = AudioEncoder("fake-audio", freeze=False)
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        text_enc = TextEncoder("fake-text", freeze=False)
    model = GLCLAPModel(
        audio_encoder=audio_enc,
        text_encoder=text_enc,
        projection_heads=ModalityProjectionHeads(
            audio_input_dim=4, text_input_dim=4, projection_dim=2
        ),
    )
    loss_module = GLCLAPLoss(learnable_temperature=True)
    config = {"training": {"learning_rate": 5e-4, "encoder_lr": 1e-5, "weight_decay": 0.01}}
    optimizer = build_unfrozen_optimizer(config, model=model, loss_module=loss_module)

    # Modify a parameter to verify round-trip
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.42)

    state = TrainingState(current_epoch=7, best_validation_loss=0.33, epochs_without_improvement=1)
    ckpt_path = tmp_path / "unfrozen_rt.pt"
    save_unfrozen_checkpoint(
        checkpoint_path=ckpt_path,
        model=model,
        loss_module=loss_module,
        optimizer=optimizer,
        state=state,
        config=config,
    )

    # Build fresh model and load
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        audio_enc2 = AudioEncoder("fake-audio", freeze=False)
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        text_enc2 = TextEncoder("fake-text", freeze=False)
    model2 = GLCLAPModel(
        audio_encoder=audio_enc2,
        text_encoder=text_enc2,
        projection_heads=ModalityProjectionHeads(
            audio_input_dim=4, text_input_dim=4, projection_dim=2
        ),
    )
    loss2 = GLCLAPLoss(learnable_temperature=True)
    opt2 = build_unfrozen_optimizer(config, model=model2, loss_module=loss2)

    loaded_state = load_unfrozen_checkpoint(
        checkpoint_path=ckpt_path,
        model=model2,
        loss_module=loss2,
        optimizer=opt2,
    )

    assert loaded_state.current_epoch == 7
    assert loaded_state.best_validation_loss == 0.33

    for (n1, p1), (_n2, p2) in zip(
        model.named_parameters(), model2.named_parameters(), strict=False
    ):
        assert torch.allclose(p1, p2), f"Mismatch in {n1}"
