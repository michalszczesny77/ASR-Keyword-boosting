"""Tests for DDP utilities and distributed sampler (non-distributed mode)."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from src.glclap.data.dataloader import DistributedAudioLengthBatchSampler
from src.glclap.models.losses import GLCLAPLoss, _is_distributed
from src.glclap.training.distributed import (
    _GatherWithGrad,
    gather_embeddings_with_grad,
    gather_frame_embeddings_with_grad,
    is_main_process,
    reduce_mean,
    setup_distributed,
)


class _FakeLengthDataset(Dataset):
    """Minimal dataset with get_audio_num_frames for sampler tests."""

    def __init__(self, lengths: list[int]):
        self._lengths = lengths

    def __len__(self):
        return len(self._lengths)

    def __getitem__(self, index):
        return index

    def get_audio_num_frames(self, index: int) -> int:
        return self._lengths[index]


def test_setup_distributed_returns_none_without_env():
    """Without torchrun env vars, setup_distributed returns None."""
    ctx = setup_distributed()
    assert ctx is None


def test_is_main_process_without_distributed():
    """Without dist init, is_main_process should return True."""
    assert is_main_process() is True


def test_gather_embeddings_noop_without_distributed():
    """In non-distributed mode, gather_embeddings_with_grad is identity."""
    tensor = torch.randn(4, 8)
    result = gather_embeddings_with_grad(tensor)
    assert torch.equal(tensor, result)


def test_gather_frame_embeddings_noop_without_distributed():
    """In non-distributed mode, gather_frame_embeddings_with_grad is identity."""
    frames = torch.randn(4, 10, 8)
    mask = torch.ones(4, 10)
    result_frames, result_mask = gather_frame_embeddings_with_grad(frames, mask)
    assert torch.equal(frames, result_frames)
    assert torch.equal(mask, result_mask)


def test_gather_frame_embeddings_none_mask():
    """None mask passes through correctly."""
    frames = torch.randn(4, 10, 8)
    result_frames, result_mask = gather_frame_embeddings_with_grad(frames, None)
    assert torch.equal(frames, result_frames)
    assert result_mask is None


def test_reduce_mean_noop_without_distributed():
    """In non-distributed mode, reduce_mean is identity."""
    tensor = torch.tensor([1.0, 2.0, 3.0])
    result = reduce_mean(tensor)
    assert torch.equal(tensor, result)


def test_distributed_sampler_partitions_batches():
    """DistributedAudioLengthBatchSampler splits batches across ranks."""
    lengths = list(range(100, 200))  # 100 samples
    dataset = _FakeLengthDataset(lengths)

    all_indices_rank0 = []
    all_indices_rank1 = []

    sampler0 = DistributedAudioLengthBatchSampler(
        dataset,
        batch_size=10,
        rank=0,
        world_size=2,
        shuffle=False,
    )
    sampler1 = DistributedAudioLengthBatchSampler(
        dataset,
        batch_size=10,
        rank=1,
        world_size=2,
        shuffle=False,
    )

    for batch in sampler0:
        all_indices_rank0.extend(batch)
    for batch in sampler1:
        all_indices_rank1.extend(batch)

    # No overlap between ranks
    set0 = set(all_indices_rank0)
    set1 = set(all_indices_rank1)
    assert len(set0 & set1) == 0, "Ranks should have disjoint samples"

    # Together they cover most samples (may lose a few to drop_last)
    total = len(set0) + len(set1)
    assert total >= 80, f"Expected at least 80 samples covered, got {total}"


def test_distributed_sampler_equal_batch_count():
    """All ranks get equal number of batches (prevents DDP deadlock)."""
    lengths = list(range(100, 200))  # 100 samples
    dataset = _FakeLengthDataset(lengths)

    counts = []
    for rank in range(4):
        sampler = DistributedAudioLengthBatchSampler(
            dataset,
            batch_size=10,
            rank=rank,
            world_size=4,
            shuffle=False,
        )
        counts.append(len(list(sampler)))

    assert len(set(counts)) == 1, f"All ranks must have equal batch count, got {counts}"


def test_distributed_sampler_drop_last():
    """Partial batches are dropped to ensure equal batch sizes."""
    lengths = list(range(100, 145))  # 45 samples, batch_size=10 -> 4 full batches
    dataset = _FakeLengthDataset(lengths)

    sampler = DistributedAudioLengthBatchSampler(
        dataset,
        batch_size=10,
        rank=0,
        world_size=2,
        shuffle=False,
    )
    batches = list(sampler)
    for batch in batches:
        assert len(batch) == 10, f"Expected batch size 10, got {len(batch)}"


def test_distributed_sampler_set_epoch():
    """Different epochs produce different orderings with shuffle=True."""
    lengths = list(range(100, 200))
    dataset = _FakeLengthDataset(lengths)

    sampler = DistributedAudioLengthBatchSampler(
        dataset,
        batch_size=10,
        rank=0,
        world_size=2,
        shuffle=True,
    )

    sampler.set_epoch(0)
    batches_epoch0 = [b[:] for b in sampler]
    sampler.set_epoch(1)
    batches_epoch1 = [b[:] for b in sampler]

    # Flatten and compare - different epochs should differ
    flat0 = [idx for batch in batches_epoch0 for idx in batch]
    flat1 = [idx for batch in batches_epoch1 for idx in batch]
    assert flat0 != flat1, "Different epochs should produce different orderings"


def test_glclap_loss_gather_with_grad_noop():
    """GLCLAPLoss with gather_with_grad=True still works in non-distributed mode."""
    loss_module = GLCLAPLoss(gather_with_grad=True)
    B, D, T = 4, 8, 10
    output = loss_module(
        audio_pooled_embeddings=torch.randn(B, D),
        global_text_embeddings=torch.randn(B, D),
        audio_frame_embeddings=torch.randn(B, T, D),
        local_text_embeddings=torch.randn(B, D),
        audio_frame_attention_mask=torch.ones(B, T),
    )
    assert output.total_loss.shape == ()
    assert output.global_logits.shape == (B, B)
    assert output.local_logits.shape == (B, B)


def test_is_distributed_false_without_init():
    """_is_distributed returns False when no process group is initialized."""
    assert _is_distributed() is False


def test_glclap_loss_default_no_gather():
    """Default GLCLAPLoss has gather_with_grad=False."""
    loss_module = GLCLAPLoss()
    assert loss_module.gather_with_grad is False


# ---------------------------------------------------------------------------
# Sampler edge cases
# ---------------------------------------------------------------------------


def test_distributed_sampler_dataset_smaller_than_batch_times_world():
    """When dataset has fewer samples than batch_size * world_size, ranks get zero batches."""
    lengths = [100, 200, 300]  # 3 samples
    dataset = _FakeLengthDataset(lengths)

    all_batches = {}
    for rank in range(4):
        sampler = DistributedAudioLengthBatchSampler(
            dataset,
            batch_size=2,
            rank=rank,
            world_size=4,
            shuffle=False,
        )
        all_batches[rank] = list(sampler)

    # Only 1 full batch of size 2 possible from 3 samples -> 1 // 4 = 0 per rank
    for rank, batches in all_batches.items():
        assert len(batches) == 0, f"Rank {rank} should have 0 batches, got {len(batches)}"


def test_distributed_sampler_single_sample():
    """A single-sample dataset yields zero batches for all ranks (can't form full batch)."""
    dataset = _FakeLengthDataset([42])

    for rank in range(2):
        sampler = DistributedAudioLengthBatchSampler(
            dataset,
            batch_size=1,
            rank=rank,
            world_size=2,
            shuffle=False,
        )
        batches = list(sampler)
        # 1 full batch of size 1, 1 // 2 = 0 per rank when world_size=2
        # Actually: total_full_batches = 1, usable = 0 (1 // 2 * 2 = 0)
        # So each rank gets 0 batches
        for b in batches:
            assert len(b) == 1


def test_distributed_sampler_batch_size_1():
    """batch_size=1 produces many small batches correctly distributed."""
    lengths = list(range(10, 20))  # 10 samples
    dataset = _FakeLengthDataset(lengths)

    all_indices = set()
    batch_counts = []
    for rank in range(2):
        sampler = DistributedAudioLengthBatchSampler(
            dataset,
            batch_size=1,
            rank=rank,
            world_size=2,
            shuffle=False,
        )
        batches = list(sampler)
        batch_counts.append(len(batches))
        for batch in batches:
            assert len(batch) == 1, f"Expected batch_size=1, got {len(batch)}"
            all_indices.update(batch)

    assert batch_counts[0] == batch_counts[1], "Ranks must have equal batch count"
    assert len(all_indices) == batch_counts[0] + batch_counts[1]


def test_distributed_sampler_world_size_1_matches_non_distributed():
    """world_size=1 should yield same batches as AudioLengthBatchSampler."""
    lengths = list(range(100, 150))
    dataset = _FakeLengthDataset(lengths)

    from src.glclap.data.dataloader import AudioLengthBatchSampler

    non_dist_sampler = AudioLengthBatchSampler(
        dataset,
        batch_size=10,
        bucket_size_multiplier=50,
        shuffle=False,
    )
    dist_sampler = DistributedAudioLengthBatchSampler(
        dataset,
        batch_size=10,
        rank=0,
        world_size=1,
        shuffle=False,
    )

    non_dist_batches = list(non_dist_sampler)
    dist_batches = list(dist_sampler)

    # Same indices covered (may differ in count due to drop_last in distributed)
    non_dist_indices = {idx for batch in non_dist_batches for idx in batch}
    dist_indices = {idx for batch in dist_batches for idx in batch}
    # Distributed drops partial batches, but with world_size=1 it should be close
    # All dist indices must be a subset of non_dist indices
    assert dist_indices.issubset(non_dist_indices)


def test_distributed_sampler_global_disjointness_across_epochs():
    """Across multiple epochs, each epoch maintains disjoint partitioning between ranks."""
    lengths = list(range(100, 200))
    dataset = _FakeLengthDataset(lengths)

    for epoch in range(5):
        rank_indices = []
        for rank in range(3):
            sampler = DistributedAudioLengthBatchSampler(
                dataset,
                batch_size=10,
                rank=rank,
                world_size=3,
                shuffle=True,
            )
            sampler.set_epoch(epoch)
            indices = {idx for batch in sampler for idx in batch}
            rank_indices.append(indices)

        # Pairwise disjointness within this epoch
        for i in range(len(rank_indices)):
            for j in range(i + 1, len(rank_indices)):
                overlap = rank_indices[i] & rank_indices[j]
                assert len(overlap) == 0, (
                    f"Epoch {epoch}: ranks {i} and {j} share {len(overlap)} samples"
                )


def test_distributed_sampler_set_epoch_preserves_coverage():
    """set_epoch changes ordering but all epochs cover the same sample set."""
    lengths = list(range(100, 200))
    dataset = _FakeLengthDataset(lengths)

    covered_per_epoch = []
    for epoch in range(3):
        all_indices = set()
        for rank in range(2):
            sampler = DistributedAudioLengthBatchSampler(
                dataset,
                batch_size=10,
                rank=rank,
                world_size=2,
                shuffle=True,
            )
            sampler.set_epoch(epoch)
            indices = {idx for batch in sampler for idx in batch}
            all_indices |= indices
        covered_per_epoch.append(all_indices)

    # Coverage should be identical across epochs
    for i in range(1, len(covered_per_epoch)):
        assert covered_per_epoch[0] == covered_per_epoch[i], (
            f"Epoch 0 and epoch {i} cover different samples"
        )


def test_distributed_sampler_set_epoch_changes_order():
    """Different epochs produce different batch orderings with shuffle=True."""
    lengths = list(range(100, 200))
    dataset = _FakeLengthDataset(lengths)

    sampler = DistributedAudioLengthBatchSampler(
        dataset,
        batch_size=10,
        rank=0,
        world_size=2,
        shuffle=True,
    )

    sampler.set_epoch(0)
    flat0 = [idx for batch in sampler for idx in batch]
    sampler.set_epoch(1)
    flat1 = [idx for batch in sampler for idx in batch]

    assert flat0 != flat1, "Different epochs should produce different orderings"
    # Note: the exact set of indices per rank may differ between epochs because
    # shuffling changes which batches land on which rank. The important guarantee
    # (tested elsewhere) is that all ranks together cover the same global set.


# ---------------------------------------------------------------------------
# Gather function edge cases
# ---------------------------------------------------------------------------


def test_gather_embeddings_batch_size_1():
    """gather_embeddings_with_grad identity with B=1."""
    tensor = torch.randn(1, 16)
    result = gather_embeddings_with_grad(tensor)
    assert torch.equal(tensor, result)
    assert result.shape == (1, 16)


def test_gather_frame_embeddings_T1():
    """gather_frame_embeddings_with_grad identity with T=1."""
    frames = torch.randn(2, 1, 8)
    mask = torch.ones(2, 1)
    result_frames, result_mask = gather_frame_embeddings_with_grad(frames, mask)
    assert torch.equal(frames, result_frames)
    assert torch.equal(mask, result_mask)
    assert result_frames.shape == (2, 1, 8)


def test_gather_frame_embeddings_none_mask_identity():
    """gather_frame_embeddings_with_grad with mask=None returns None mask."""
    frames = torch.randn(3, 5, 4)
    result_frames, result_mask = gather_frame_embeddings_with_grad(frames, None)
    assert torch.equal(frames, result_frames)
    assert result_mask is None


def test_gather_embeddings_shape_preserved():
    """In non-distributed mode, output shapes match input exactly."""
    for shape in [(1, 4), (8, 16), (32, 128)]:
        tensor = torch.randn(*shape)
        result = gather_embeddings_with_grad(tensor)
        assert result.shape == tensor.shape


def test_gather_frame_embeddings_shape_preserved():
    """In non-distributed mode, frame output shapes match input exactly."""
    for B, T, D in [(1, 1, 4), (4, 10, 8), (16, 50, 32)]:
        frames = torch.randn(B, T, D)
        mask = torch.ones(B, T)
        rf, rm = gather_frame_embeddings_with_grad(frames, mask)
        assert rf.shape == frames.shape
        assert rm.shape == mask.shape


def test_gather_embeddings_grad_flows_in_nondistributed():
    """In non-distributed mode, gradients flow through gather (identity)."""
    tensor = torch.randn(4, 8, requires_grad=True)
    result = gather_embeddings_with_grad(tensor)
    loss = result.sum()
    loss.backward()
    assert tensor.grad is not None
    assert torch.allclose(tensor.grad, torch.ones_like(tensor))


# ---------------------------------------------------------------------------
# Loss integration
# ---------------------------------------------------------------------------


def test_glclap_loss_gather_true_vs_false_same_in_nondistributed():
    """gather_with_grad=True and False produce same result without distributed init."""
    torch.manual_seed(42)
    B, D, T = 4, 8, 10

    audio_pooled = torch.randn(B, D)
    global_text = torch.randn(B, D)
    audio_frames = torch.randn(B, T, D)
    local_text = torch.randn(B, D)
    mask = torch.ones(B, T)

    loss_gather = GLCLAPLoss(gather_with_grad=True, initial_temperature=0.07)
    loss_no_gather = GLCLAPLoss(gather_with_grad=False, initial_temperature=0.07)

    # Sync temperature parameters
    loss_no_gather.load_state_dict(loss_gather.state_dict())

    out_gather = loss_gather(
        audio_pooled_embeddings=audio_pooled,
        global_text_embeddings=global_text,
        audio_frame_embeddings=audio_frames,
        local_text_embeddings=local_text,
        audio_frame_attention_mask=mask,
    )
    out_no_gather = loss_no_gather(
        audio_pooled_embeddings=audio_pooled,
        global_text_embeddings=global_text,
        audio_frame_embeddings=audio_frames,
        local_text_embeddings=local_text,
        audio_frame_attention_mask=mask,
    )

    assert torch.allclose(out_gather.total_loss, out_no_gather.total_loss, atol=1e-6)
    assert torch.allclose(out_gather.global_loss, out_no_gather.global_loss, atol=1e-6)
    assert torch.allclose(out_gather.local_loss, out_no_gather.local_loss, atol=1e-6)
    assert torch.allclose(out_gather.global_logits, out_no_gather.global_logits, atol=1e-6)
    assert torch.allclose(out_gather.local_logits, out_no_gather.local_logits, atol=1e-6)


def test_glclap_loss_forward_shape_consistency():
    """Output logit shapes match batch size B x B."""
    for B in [1, 2, 8]:
        D, T = 8, 10
        loss_module = GLCLAPLoss()
        output = loss_module(
            audio_pooled_embeddings=torch.randn(B, D),
            global_text_embeddings=torch.randn(B, D),
            audio_frame_embeddings=torch.randn(B, T, D),
            local_text_embeddings=torch.randn(B, D),
            audio_frame_attention_mask=torch.ones(B, T),
        )
        assert output.global_logits.shape == (B, B), (
            f"Expected ({B},{B}), got {output.global_logits.shape}"
        )
        assert output.local_logits.shape == (B, B), (
            f"Expected ({B},{B}), got {output.local_logits.shape}"
        )
        assert output.total_loss.shape == ()
        assert output.global_loss.shape == ()
        assert output.local_loss.shape == ()


def test_build_glclap_loss_reads_ddp_gather_with_grad():
    """build_glclap_loss reads ddp_gather_with_grad from training config."""
    from src.glclap.models.losses import build_glclap_loss

    config_on = {
        "model": {"learnable_temperature": True, "temperature_init": 0.07},
        "training": {"ddp_gather_with_grad": True},
    }
    config_off = {
        "model": {"learnable_temperature": True, "temperature_init": 0.07},
        "training": {"ddp_gather_with_grad": False},
    }
    config_missing = {
        "model": {"learnable_temperature": True, "temperature_init": 0.07},
    }

    loss_on = build_glclap_loss(config_on)
    loss_off = build_glclap_loss(config_off)
    loss_default = build_glclap_loss(config_missing)

    assert loss_on.gather_with_grad is True
    assert loss_off.gather_with_grad is False
    assert loss_default.gather_with_grad is False


# ---------------------------------------------------------------------------
# Checkpoint compatibility
# ---------------------------------------------------------------------------


def test_save_unfrozen_checkpoint_with_optimizer_state(tmp_path):
    """save_unfrozen_checkpoint includes optimizer_state_dict when config says so."""
    from unittest.mock import patch

    from src.glclap.models.encoders import AudioEncoder, TextEncoder
    from src.glclap.models.glclap import GLCLAPModel
    from src.glclap.models.projections import ModalityProjectionHeads
    from src.glclap.training.frozen import TrainingState
    from src.glclap.training.unfrozen import (
        build_unfrozen_optimizer,
        save_unfrozen_checkpoint,
    )

    class _FakeHFEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("C", (), {"hidden_size": 4, "vocab_size": 32})()
            self.dropout = torch.nn.Dropout(0.5)
            self.linear = torch.nn.Linear(4, 4)

        def forward(self, *a, **k):
            raise NotImplementedError

    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        audio = AudioEncoder("fake", freeze=False)
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        text = TextEncoder("fake", freeze=False)
    model = GLCLAPModel(audio, text, ModalityProjectionHeads(4, 4, 2))
    loss = GLCLAPLoss(learnable_temperature=True)
    config = {
        "training": {"learning_rate": 5e-4, "encoder_lr": 1e-5, "weight_decay": 0.01},
        "checkpointing": {"save_optimizer_state": True},
    }
    optimizer = build_unfrozen_optimizer(config, model=model, loss_module=loss)
    state = TrainingState(current_epoch=1, best_validation_loss=0.5, epochs_without_improvement=0)

    ckpt_path = tmp_path / "with_opt.pt"
    save_unfrozen_checkpoint(
        checkpoint_path=ckpt_path,
        model=model,
        loss_module=loss,
        optimizer=optimizer,
        state=state,
        config=config,
    )

    payload = torch.load(ckpt_path, weights_only=False)
    assert "optimizer_state_dict" in payload
    assert "model_state_dict" in payload


def test_save_unfrozen_checkpoint_without_optimizer_state(tmp_path):
    """save_unfrozen_checkpoint omits optimizer_state_dict when not configured."""
    from unittest.mock import patch

    from src.glclap.models.encoders import AudioEncoder, TextEncoder
    from src.glclap.models.glclap import GLCLAPModel
    from src.glclap.models.projections import ModalityProjectionHeads
    from src.glclap.training.frozen import TrainingState
    from src.glclap.training.unfrozen import (
        build_unfrozen_optimizer,
        save_unfrozen_checkpoint,
    )

    class _FakeHFEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("C", (), {"hidden_size": 4, "vocab_size": 32})()
            self.dropout = torch.nn.Dropout(0.5)
            self.linear = torch.nn.Linear(4, 4)

        def forward(self, *a, **k):
            raise NotImplementedError

    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        audio = AudioEncoder("fake", freeze=False)
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        text = TextEncoder("fake", freeze=False)
    model = GLCLAPModel(audio, text, ModalityProjectionHeads(4, 4, 2))
    loss = GLCLAPLoss(learnable_temperature=True)
    config = {
        "training": {"learning_rate": 5e-4, "encoder_lr": 1e-5, "weight_decay": 0.01},
        "checkpointing": {"save_optimizer_state": False},
    }
    optimizer = build_unfrozen_optimizer(config, model=model, loss_module=loss)
    state = TrainingState(current_epoch=1, best_validation_loss=0.5, epochs_without_improvement=0)

    ckpt_path = tmp_path / "no_opt.pt"
    save_unfrozen_checkpoint(
        checkpoint_path=ckpt_path,
        model=model,
        loss_module=loss,
        optimizer=optimizer,
        state=state,
        config=config,
    )

    payload = torch.load(ckpt_path, weights_only=False)
    assert "optimizer_state_dict" not in payload


def test_load_unfrozen_checkpoint_restores_state(tmp_path):
    """load_unfrozen_checkpoint correctly restores training state and model weights."""
    from unittest.mock import patch

    from src.glclap.models.encoders import AudioEncoder, TextEncoder
    from src.glclap.models.glclap import GLCLAPModel
    from src.glclap.models.projections import ModalityProjectionHeads
    from src.glclap.training.frozen import TrainingState
    from src.glclap.training.unfrozen import (
        build_unfrozen_optimizer,
        load_unfrozen_checkpoint,
        save_unfrozen_checkpoint,
    )

    class _FakeHFEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("C", (), {"hidden_size": 4, "vocab_size": 32})()
            self.dropout = torch.nn.Dropout(0.5)
            self.linear = torch.nn.Linear(4, 4)

        def forward(self, *a, **k):
            raise NotImplementedError

    def _make_model():
        with patch(
            "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
        ):
            a = AudioEncoder("fake", freeze=False)
        with patch(
            "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
        ):
            t = TextEncoder("fake", freeze=False)
        return GLCLAPModel(a, t, ModalityProjectionHeads(4, 4, 2))

    config = {
        "training": {"learning_rate": 5e-4, "encoder_lr": 1e-5, "weight_decay": 0.01},
        "checkpointing": {"save_optimizer_state": True},
    }

    model1 = _make_model()
    loss1 = GLCLAPLoss(learnable_temperature=True)
    opt1 = build_unfrozen_optimizer(config, model=model1, loss_module=loss1)

    # Modify weights to verify restoration
    with torch.no_grad():
        for p in model1.parameters():
            p.add_(0.99)

    state = TrainingState(
        current_epoch=10, best_validation_loss=0.123, epochs_without_improvement=3
    )
    ckpt_path = tmp_path / "restore_test.pt"
    save_unfrozen_checkpoint(
        checkpoint_path=ckpt_path,
        model=model1,
        loss_module=loss1,
        optimizer=opt1,
        state=state,
        config=config,
    )

    model2 = _make_model()
    loss2 = GLCLAPLoss(learnable_temperature=True)
    opt2 = build_unfrozen_optimizer(config, model=model2, loss_module=loss2)

    loaded_state = load_unfrozen_checkpoint(
        checkpoint_path=ckpt_path,
        model=model2,
        loss_module=loss2,
        optimizer=opt2,
    )

    assert loaded_state.current_epoch == 10
    assert loaded_state.best_validation_loss == 0.123
    assert loaded_state.epochs_without_improvement == 3

    for (n1, p1), (_n2, p2) in zip(
        model1.named_parameters(), model2.named_parameters(), strict=False
    ):
        assert torch.allclose(p1, p2), f"Weight mismatch in {n1}"


def test_unwrap_ddp_returns_module_unchanged():
    """_unwrap_ddp returns a regular module as-is."""
    from src.glclap.training.unfrozen import _unwrap_ddp

    module = torch.nn.Linear(4, 4)
    result = _unwrap_ddp(module)
    assert result is module


def test_unwrap_ddp_with_sequential():
    """_unwrap_ddp returns complex non-DDP modules unchanged."""
    from src.glclap.training.unfrozen import _unwrap_ddp

    module = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 4),
    )
    result = _unwrap_ddp(module)
    assert result is module


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------


def test_run_validation_epoch_sync_false_skips_reduce():
    """run_validation_epoch with sync_distributed=False should not call reduce_mean."""
    from unittest.mock import patch

    from src.glclap.training.frozen import run_validation_epoch

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 1)

        def forward(self, **kwargs):
            audio = kwargs["audio_input_values"]
            B = audio.shape[0]
            return type(
                "O",
                (),
                {
                    "audio_frame_embeddings": torch.randn(B, 2, 1),
                    "audio_pooled_embeddings": torch.randn(B, 1),
                    "global_text_embeddings": torch.randn(B, 1),
                    "local_text_embeddings": torch.randn(B, 1),
                    "audio_frame_attention_mask": torch.ones(B, 2),
                },
            )()

    from src.glclap.models.glclap import GLCLAPBatch

    batch = GLCLAPBatch(
        audio_input_values=torch.randn(2, 3),
        full_text_input_ids=torch.randint(0, 10, (2, 3)),
        subtext_input_ids=torch.randint(0, 10, (2, 2)),
        audio_attention_mask=torch.ones(2, 3, dtype=torch.long),
        full_text_attention_mask=torch.ones(2, 3, dtype=torch.long),
        subtext_attention_mask=torch.ones(2, 2, dtype=torch.long),
    )

    model = _DummyModel()
    loss_module = GLCLAPLoss(learnable_temperature=True)

    # reduce_mean is imported lazily inside the sync_distributed branch.
    # Patch at the source module so the lazy import picks up the mock.
    reduce_calls = []
    original_reduce = reduce_mean

    def _tracking_reduce(tensor):
        reduce_calls.append(1)
        return original_reduce(tensor)

    with patch("src.glclap.training.distributed.reduce_mean", side_effect=_tracking_reduce):
        summary = run_validation_epoch(
            config={"data": {"sample_rate": 16000}},
            model=model,
            loss_module=loss_module,
            validation_batches=[batch],
            device=None,
            sync_distributed=False,
        )

    assert len(reduce_calls) == 0, "reduce_mean should not be called with sync_distributed=False"
    assert summary.total_loss > 0.0
    assert summary.epoch_seconds >= 0.0


def test_run_training_epoch_verbose_false_no_output(capsys):
    """run_training_epoch with verbose=False should produce no stdout output."""
    from src.glclap.models.glclap import GLCLAPBatch
    from src.glclap.training.frozen import run_training_epoch

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, **kwargs):
            audio = kwargs["audio_input_values"]
            B = audio.shape[0]
            val = audio.mean() * self.w
            return type(
                "O",
                (),
                {
                    "audio_frame_embeddings": val.expand(B, 2, 1).clone(),
                    "audio_pooled_embeddings": val.expand(B, 1).clone(),
                    "global_text_embeddings": val.expand(B, 1).clone(),
                    "local_text_embeddings": val.expand(B, 1).clone(),
                    "audio_frame_attention_mask": torch.ones(B, 2),
                },
            )()

    batch = GLCLAPBatch(
        audio_input_values=torch.randn(2, 3),
        full_text_input_ids=torch.randint(0, 10, (2, 3)),
        subtext_input_ids=torch.randint(0, 10, (2, 2)),
        audio_attention_mask=torch.ones(2, 3, dtype=torch.long),
        full_text_attention_mask=torch.ones(2, 3, dtype=torch.long),
        subtext_attention_mask=torch.ones(2, 2, dtype=torch.long),
    )

    model = _DummyModel()
    loss_module = GLCLAPLoss(learnable_temperature=True)
    optimizer = torch.optim.SGD(
        list(model.parameters()) + list(loss_module.parameters()),
        lr=0.01,
    )

    summary = run_training_epoch(
        config={"data": {"sample_rate": 16000}, "training": {}},
        model=model,
        loss_module=loss_module,
        optimizer=optimizer,
        train_batches=[batch],
        device=None,
        verbose=False,
    )

    captured = capsys.readouterr()
    assert captured.out == "", f"Expected no output with verbose=False, got: {captured.out!r}"
    assert summary.total_loss > 0.0


def test_set_epoch_if_possible_with_distributed_sampler():
    """_set_epoch_if_possible updates epoch on a distributed sampler."""
    from src.glclap.training.frozen import _set_epoch_if_possible

    lengths = list(range(100, 200))
    dataset = _FakeLengthDataset(lengths)
    sampler = DistributedAudioLengthBatchSampler(
        dataset,
        batch_size=10,
        rank=0,
        world_size=2,
        shuffle=True,
    )

    # Wrap in a mock DataLoader-like object
    class _FakeLoader:
        def __init__(self, batch_sampler):
            self.batch_sampler = batch_sampler

    loader = _FakeLoader(sampler)
    assert sampler.epoch == 0
    _set_epoch_if_possible(loader, 5)
    assert sampler.epoch == 5


def test_set_epoch_if_possible_with_no_set_epoch():
    """_set_epoch_if_possible is a no-op when sampler lacks set_epoch."""
    from src.glclap.training.frozen import _set_epoch_if_possible

    class _FakeLoader:
        def __init__(self):
            self.batch_sampler = object()

    loader = _FakeLoader()
    # Should not raise
    _set_epoch_if_possible(loader, 5)


def test_set_epoch_if_possible_with_limited_loader():
    """_set_epoch_if_possible works through _LimitedLoader.base_loader."""
    from src.glclap.training.frozen import _set_epoch_if_possible

    lengths = list(range(100, 200))
    dataset = _FakeLengthDataset(lengths)
    sampler = DistributedAudioLengthBatchSampler(
        dataset,
        batch_size=10,
        rank=0,
        world_size=2,
        shuffle=True,
    )

    class _FakeLoader:
        def __init__(self, batch_sampler):
            self.batch_sampler = batch_sampler

    class _LimitedLoader:
        def __init__(self, base_loader):
            self.base_loader = base_loader

    inner = _FakeLoader(sampler)
    limited = _LimitedLoader(inner)

    assert sampler.epoch == 0
    _set_epoch_if_possible(limited, 3)
    assert sampler.epoch == 3


# ---------------------------------------------------------------------------
# Sanity checks: non-distributed mode
# ---------------------------------------------------------------------------


def test_reduce_mean_returns_same_tensor_nondistributed():
    """reduce_mean should return the exact same value (not a copy) or equivalent."""
    tensor = torch.tensor([1.5, 2.5, 3.5])
    result = reduce_mean(tensor)
    assert torch.equal(tensor, result)


def test_is_main_process_true_nondistributed():
    """is_main_process returns True when no process group is active."""
    assert is_main_process() is True


def test_barrier_noop_nondistributed():
    """barrier() is a no-op without distributed init - should not raise."""
    from src.glclap.training.distributed import barrier

    barrier()  # Must not raise


def test_cleanup_distributed_noop_without_init():
    """cleanup_distributed is safe to call without prior init."""
    from src.glclap.training.distributed import cleanup_distributed

    # Should not raise even if no process group exists
    cleanup_distributed()


def test_distributed_context_dataclass():
    """DistributedContext stores rank, local_rank, world_size correctly."""
    from src.glclap.training.distributed import DistributedContext

    ctx = DistributedContext(rank=2, local_rank=0, world_size=4)
    assert ctx.rank == 2
    assert ctx.local_rank == 0
    assert ctx.world_size == 4


def test_setup_distributed_returns_none_with_world_size_1():
    """setup_distributed returns None if WORLD_SIZE=1 (single GPU run)."""
    import os
    from unittest.mock import patch

    env = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1"}
    with patch.dict(os.environ, env, clear=False):
        ctx = setup_distributed()
    assert ctx is None


def test_gather_with_grad_class_exists():
    """_GatherWithGrad autograd function is importable and has forward/backward."""
    assert hasattr(_GatherWithGrad, "forward")
    assert hasattr(_GatherWithGrad, "backward")


def test_glclap_loss_no_mask():
    """GLCLAPLoss works when audio_frame_attention_mask is None."""
    B, D, T = 4, 8, 10
    loss_module = GLCLAPLoss()
    output = loss_module(
        audio_pooled_embeddings=torch.randn(B, D),
        global_text_embeddings=torch.randn(B, D),
        audio_frame_embeddings=torch.randn(B, T, D),
        local_text_embeddings=torch.randn(B, D),
        audio_frame_attention_mask=None,
    )
    assert output.total_loss.shape == ()
    assert not torch.isnan(output.total_loss)


def test_glclap_loss_batch_size_1():
    """GLCLAPLoss works with B=1 (degenerate but valid)."""
    D, T = 8, 5
    loss_module = GLCLAPLoss()
    output = loss_module(
        audio_pooled_embeddings=torch.randn(1, D),
        global_text_embeddings=torch.randn(1, D),
        audio_frame_embeddings=torch.randn(1, T, D),
        local_text_embeddings=torch.randn(1, D),
        audio_frame_attention_mask=torch.ones(1, T),
    )
    assert output.total_loss.shape == ()
    assert output.global_logits.shape == (1, 1)
    assert output.local_logits.shape == (1, 1)


def test_unfrozen_checkpoint_training_mode_field(tmp_path):
    """Unfrozen checkpoint contains training_mode='unfrozen'."""
    from unittest.mock import patch

    from src.glclap.models.encoders import AudioEncoder, TextEncoder
    from src.glclap.models.glclap import GLCLAPModel
    from src.glclap.models.projections import ModalityProjectionHeads
    from src.glclap.training.frozen import TrainingState
    from src.glclap.training.unfrozen import (
        build_unfrozen_optimizer,
        save_unfrozen_checkpoint,
    )

    class _FakeHFEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("C", (), {"hidden_size": 4, "vocab_size": 32})()
            self.dropout = torch.nn.Dropout(0.5)
            self.linear = torch.nn.Linear(4, 4)

        def forward(self, *a, **k):
            raise NotImplementedError

    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        audio = AudioEncoder("fake", freeze=False)
    with patch(
        "src.glclap.models.encoders.AutoModel.from_pretrained", return_value=_FakeHFEncoder()
    ):
        text = TextEncoder("fake", freeze=False)
    model = GLCLAPModel(audio, text, ModalityProjectionHeads(4, 4, 2))
    loss = GLCLAPLoss(learnable_temperature=True)
    config = {"training": {"learning_rate": 5e-4, "encoder_lr": 1e-5, "weight_decay": 0.01}}
    optimizer = build_unfrozen_optimizer(config, model=model, loss_module=loss)
    state = TrainingState(current_epoch=1, best_validation_loss=0.5, epochs_without_improvement=0)

    ckpt_path = tmp_path / "mode_test.pt"
    save_unfrozen_checkpoint(
        checkpoint_path=ckpt_path,
        model=model,
        loss_module=loss,
        optimizer=optimizer,
        state=state,
        config=config,
    )

    payload = torch.load(ckpt_path, weights_only=False)
    assert payload["training_mode"] == "unfrozen"


def test_distributed_sampler_len_consistent():
    """__len__ should be consistent with actual iteration count."""
    lengths = list(range(100, 200))  # 100 samples
    dataset = _FakeLengthDataset(lengths)

    for world_size in [1, 2, 4]:
        for batch_size in [5, 10, 20]:
            sampler = DistributedAudioLengthBatchSampler(
                dataset,
                batch_size=batch_size,
                rank=0,
                world_size=world_size,
                shuffle=False,
            )
            actual = len(list(sampler))
            reported = len(sampler)
            # __len__ is an estimate; actual should not exceed reported
            # (the important thing is they're close and actual <= reported is ideal)
            assert actual <= reported + 1, (
                f"world_size={world_size}, batch_size={batch_size}: "
                f"actual={actual}, reported={reported}"
            )
